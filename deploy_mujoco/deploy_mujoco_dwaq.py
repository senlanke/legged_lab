"""MuJoCo sim-to-sim deployment for DWAQ (DreamWaQ) G1 policy.

Isaac Lab's ObservationManager with ``history_length`` maintains a **per-term**
history buffer.  Each term's 5-frame history is flattened first, then all terms
are concatenated.  The resulting layout is **term-major**::

    [ang_vel×5 | proj_grav×5 | vel_cmd×5 | jpos×5 | jvel×5 | act×5 | gait×5]
     (15)        (15)          (15)        (145)     (145)    (145)   (20) = 500

This script mirrors that ordering exactly.

Usage::

    python deploy_mujoco_dwaq.py
    python deploy_mujoco_dwaq.py --config config/g1_dwaq.yaml
"""

from __future__ import annotations

import argparse
import math
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

velocity_command = np.array([0.0, 0.0, 0.0], dtype=np.float32)
reset_requested = False


def key_callback(keycode: int) -> None:
    global reset_requested, velocity_command
    if keycode in (glfw.KEY_UP, glfw.KEY_KP_6):
        velocity_command[0] = min(velocity_command[0] + 0.2, 2.0)
    elif keycode in (glfw.KEY_DOWN, glfw.KEY_KP_4):
        velocity_command[0] = max(velocity_command[0] - 0.2, -0.4)
    elif keycode in (glfw.KEY_LEFT, glfw.KEY_KP_8):
        velocity_command[1] = min(velocity_command[1] + 0.1, 0.5)
    elif keycode in (glfw.KEY_RIGHT, glfw.KEY_KP_2):
        velocity_command[1] = max(velocity_command[1] - 0.1, -0.5)
    elif keycode in (glfw.KEY_Q, glfw.KEY_KP_9):
        velocity_command[2] = min(velocity_command[2] + 0.2, 1.0)
    elif keycode in (glfw.KEY_E, glfw.KEY_KP_3):
        velocity_command[2] = max(velocity_command[2] - 0.2, -1.0)
    elif keycode in (glfw.KEY_X, glfw.KEY_KP_5):
        velocity_command[:] = 0.0
    elif keycode == glfw.KEY_SPACE:
        reset_requested = True
        print("[INFO] Reset requested.")
        return
    else:
        return
    print(f"vel cmd: vx={velocity_command[0]:.2f}  vy={velocity_command[1]:.2f}  wz={velocity_command[2]:.2f}")


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Compute projected gravity in body frame from quaternion (w,x,y,z)."""
    w, x, y, z = quat_wxyz
    gx = 2.0 * (-z * x + w * y)
    gy = -2.0 * (z * y + w * x)
    gz = 1.0 - 2.0 * (w * w + z * z)
    return np.array([gx, gy, gz], dtype=np.float32)


def pd_control(
        target_q: np.ndarray,
        q: np.ndarray,
        kp: np.ndarray,
        dq: np.ndarray,
        kd: np.ndarray,
) -> np.ndarray:
    return (target_q - q) * kp + (0.0 - dq) * kd


def gait_phase_sin_cos(
        t: float, period: float, offset: float
) -> np.ndarray:
    """Compute [sin(2π φ_L), sin(2π φ_R), cos(2π φ_L), cos(2π φ_R)]."""
    global_phase = (t % period) / period
    phase_left = global_phase
    phase_right = (global_phase + offset) % 1.0
    return np.array(
        [
            math.sin(2.0 * math.pi * phase_left),
            math.sin(2.0 * math.pi * phase_right),
            math.cos(2.0 * math.pi * phase_left),
            math.cos(2.0 * math.pi * phase_right),
        ],
        dtype=np.float32,
    )


class TermHistoryBuffer:
    """Per-term ring buffer that mirrors Isaac Lab's per-term CircularBuffer.

    Stores ``history_length`` frames for a single observation term and
    returns them flattened (oldest → newest) on read.

    Isaac Lab's CircularBuffer fills ALL slots with the first data on the
    very first ``append`` (see ``is_first_push`` logic).  This class
    replicates that behaviour.
    """

    def __init__(self, dim: int, history_length: int) -> None:
        self.buf = np.zeros((history_length, dim), dtype=np.float32)
        self._first_push = True

    def append(self, value: np.ndarray) -> None:
        if self._first_push:
            self.buf[:] = value[np.newaxis, :]
            self._first_push = False
        else:
            self.buf[:-1] = self.buf[1:]
            self.buf[-1] = value

    def flat(self) -> np.ndarray:
        """Return ``(dim * history_length,)`` in oldest→newest order."""
        return self.buf.reshape(-1)

    def reset(self) -> None:
        self.buf[:] = 0.0
        self._first_push = True


def main() -> None:
    global reset_requested, velocity_command

    parser = argparse.ArgumentParser(description="DWAQ MuJoCo deployment")
    parser.add_argument("--config", type=str, default="config/g1_dwaq_terrain_park.yaml")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    # Unpack config
    policy_path: str = cfg["policy_path"]
    xml_path: str = cfg["xml_path"]
    sim_dt: float = cfg["simulation_dt"]
    decimation: int = cfg["control_decimation"]
    control_dt: float = sim_dt * decimation

    joint_names: list[str] = cfg["joint_names"]
    kps = np.array(cfg["kps"], dtype=np.float32)
    kds = np.array(cfg["kds"], dtype=np.float32)
    default_joint_pos = np.array(cfg["default_joint_pos"], dtype=np.float32)

    num_actions: int = cfg["num_actions"]
    hist_len: int = cfg["obs_history_length"]
    action_scale: float = cfg["action_scale"]
    gait_period: float = cfg["gait_period"]
    gait_offset: float = cfg["gait_offset"]

    # Load policy
    policy = torch.jit.load(policy_path)
    policy.eval()
    print(f"[INFO] Loaded policy from {policy_path}")

    # Load MuJoCo model
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    # Build joint index mapping: Isaac Lab order <-> MuJoCo order
    mujoco_2_lab: list[int] = []
    for jn in joint_names:
        mujoco_2_lab.append(mj_data.joint(jn).id - 1)
    lab_2_mujoco: list[int] = []
    for i in range(1, len(joint_names) + 1):
        name = mj_data.joint(i).name
        if name in joint_names:
            lab_2_mujoco.append(joint_names.index(name))

    mujoco_2_lab_arr = np.array(mujoco_2_lab)
    lab_2_mujoco_arr = np.array(lab_2_mujoco)

    # Set initial pose
    initial_qpos = mj_data.qpos.copy()
    initial_qpos[7:] = default_joint_pos[lab_2_mujoco_arr]
    initial_qvel = np.zeros_like(mj_data.qvel)
    mujoco.mj_setState(mj_model, mj_data, initial_qpos, mujoco.mjtState.mjSTATE_QPOS)
    mujoco.mj_forward(mj_model, mj_data)

    # Build soft joint limits (Isaac Lab uses soft_joint_pos_limit_factor=0.9)
    soft_factor = 0.9
    jnt_range_mujoco = np.zeros((len(joint_names), 2), dtype=np.float32)
    for mj_idx in range(len(joint_names)):
        jid = mj_idx + 1  # skip free joint (ID 0)
        if mj_model.jnt_limited[jid]:
            jnt_range_mujoco[mj_idx] = mj_model.jnt_range[jid]
        else:
            jnt_range_mujoco[mj_idx] = [-np.pi, np.pi]
    jnt_range_lab = jnt_range_mujoco[mujoco_2_lab_arr]
    midpoint = 0.5 * (jnt_range_lab[:, 0] + jnt_range_lab[:, 1])
    half_range = 0.5 * (jnt_range_lab[:, 1] - jnt_range_lab[:, 0])
    soft_lower = midpoint - soft_factor * half_range
    soft_upper = midpoint + soft_factor * half_range

    # ------------------------------------------------------------------ #
    #  Per-term history buffers (mirrors Isaac Lab ObservationManager)     #
    #  Order must match ObsHistoryCfg term declaration order exactly.      #
    # ------------------------------------------------------------------ #
    hist_ang_vel = TermHistoryBuffer(3, hist_len)  # base_ang_vel
    hist_proj_grav = TermHistoryBuffer(3, hist_len)  # projected_gravity
    hist_vel_cmd = TermHistoryBuffer(3, hist_len)  # velocity_commands
    hist_joint_pos = TermHistoryBuffer(29, hist_len)  # joint_pos_rel
    hist_joint_vel = TermHistoryBuffer(29, hist_len)  # joint_vel_rel
    hist_action = TermHistoryBuffer(29, hist_len)  # last_action
    hist_gait = TermHistoryBuffer(4, hist_len)  # gait_phase_sin_cos

    action = np.zeros(num_actions, dtype=np.float32)
    target_dof_pos_lab = default_joint_pos.copy()

    counter = 0
    episode_time = 0.0

    total_obs_dim = (3 + 3 + 3 + 29 + 29 + 29 + 4) * hist_len
    print(f"[INFO] Obs layout: term-major, total={total_obs_dim} "
          f"({hist_len} frames × 7 terms)")
    print("[INFO] Starting simulation.  Keys: Up/Down=vx, Left/Right=vy, Q/E=wz, X=stop, Space=reset.")

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_callback, show_left_ui=False,
                                      show_right_ui=False) as viewer:
        while viewer.is_running():
            step_start = time.time()

            if reset_requested:
                with viewer.lock():
                    mujoco.mj_resetData(mj_model, mj_data)
                    mj_data.qpos[:] = initial_qpos
                    mj_data.qvel[:] = initial_qvel
                    mj_data.ctrl[:] = 0.0
                    mujoco.mj_forward(mj_model, mj_data)
                velocity_command[:] = 0.0
                action[:] = 0.0
                target_dof_pos_lab[:] = default_joint_pos
                counter = 0
                episode_time = 0.0
                for hist in (
                    hist_ang_vel,
                    hist_proj_grav,
                    hist_vel_cmd,
                    hist_joint_pos,
                    hist_joint_vel,
                    hist_action,
                    hist_gait,
                ):
                    hist.reset()
                reset_requested = False
                viewer.sync(state_only=True)
                print("[INFO] Reset to initial state.")
                continue

            # PD control at simulation rate
            qj = mj_data.qpos[7:]
            dqj = mj_data.qvel[6:]
            tau = pd_control(
                target_dof_pos_lab[lab_2_mujoco_arr],
                qj,
                kps[lab_2_mujoco_arr],
                dqj,
                kds[lab_2_mujoco_arr],
            )
            mj_data.ctrl[:] = tau
            mujoco.mj_step(mj_model, mj_data)

            counter += 1
            if counter % decimation != 0:
                continue

            # === Policy step (at control frequency) ===
            qj = mj_data.qpos[7:]
            dqj = mj_data.qvel[6:]
            root_quat = mj_data.qpos[3:7]  # (w, x, y, z) in MuJoCo
            base_ang_vel = mj_data.qvel[3:6]  # body-frame angular velocity

            # Compute current values for each observation term
            cur_ang_vel = base_ang_vel.astype(np.float32)
            cur_proj_grav = projected_gravity(root_quat)
            cur_vel_cmd = velocity_command.copy()
            cur_joint_pos = (qj[mujoco_2_lab_arr] - default_joint_pos).astype(np.float32)
            cur_joint_vel = dqj[mujoco_2_lab_arr].astype(np.float32)
            cur_action = action.copy()
            cur_gait = gait_phase_sin_cos(episode_time, gait_period, gait_offset)

            # Append to per-term history buffers
            hist_ang_vel.append(cur_ang_vel)
            hist_proj_grav.append(cur_proj_grav)
            hist_vel_cmd.append(cur_vel_cmd)
            hist_joint_pos.append(cur_joint_pos)
            hist_joint_vel.append(cur_joint_vel)
            hist_action.append(cur_action)
            hist_gait.append(cur_gait)

            # Current obs (no history) — for the actor branch
            current_obs = np.concatenate([
                cur_ang_vel,  # 3
                cur_proj_grav,  # 3
                cur_vel_cmd,  # 3
                cur_joint_pos,  # 29
                cur_joint_vel,  # 29
                cur_action,  # 29
                cur_gait,  # 4
            ])  # total: 100

            # Term-major history — for the VAE encoder branch
            obs_history_flat = np.concatenate([
                hist_ang_vel.flat(),  # 3  × 5 = 15
                hist_proj_grav.flat(),  # 3  × 5 = 15
                hist_vel_cmd.flat(),  # 3  × 5 = 15
                hist_joint_pos.flat(),  # 29 × 5 = 145
                hist_joint_vel.flat(),  # 29 × 5 = 145
                hist_action.flat(),  # 29 × 5 = 145
                hist_gait.flat(),  # 4  × 5 = 20
            ])  # total: 500

            history_tensor = torch.from_numpy(obs_history_flat).unsqueeze(0)
            obs_tensor = torch.from_numpy(current_obs).unsqueeze(0)
            with torch.inference_mode():
                action[:] = policy(history_tensor, obs_tensor).numpy().squeeze()

            target_dof_pos_lab[:] = np.clip(
                action * action_scale + default_joint_pos,
                soft_lower,
                soft_upper,
            )

            episode_time += control_dt

            viewer.sync()

            # Real-time pacing
            elapsed = time.time() - step_start
            sleep_time = control_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)


if __name__ == "__main__":
    main()
