#!/usr/bin/env python3
"""MuJoCo sim2sim for Unitree G1 TS-Depth (student policy).

The TorchScript policy is expected to match ``export_ts_depth_policy.py``:

    forward(actor_obs, depth_obs, gru_hidden) -> (actions, gru_hidden_next)

Example:

    python deploy_mujoco_g1_ts_depth.py --config config/g1_ts_depth_sim2sim.yaml
    python deploy_mujoco_g1_ts_depth.py --config config/g1_ts_depth_sim2sim.yaml --no-show-depth
"""

from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

warnings.filterwarnings(
    "ignore",
    message=r".*RNN module weights are not part of single contiguous chunk.*",
    category=UserWarning,
)

import glfw
import mujoco
import mujoco.viewer
import numpy as np
import torch
import yaml

from deploy_mujoco_go2_ts_depth import (
    DepthPreviewWindow,
    ang_vel_body,
    build_depth_image_native,
    fill_camera_debug_scene,
    pd_control,
    projected_gravity,
    resolve_policy_path,
    run_ts_depth_jit_policy,
)


# G1 TS-Depth command envelope: forward-only, no lateral command.
velocity_command = np.zeros(3, dtype=np.float32)
reset_requested = False


def key_callback(keycode: int) -> None:
    """Velocity command keys: Up/Down -> vx, Left/Right -> wz, X -> stop, Space -> reset."""
    global reset_requested, velocity_command
    if keycode in (glfw.KEY_UP, glfw.KEY_KP_6):
        velocity_command[0] = min(velocity_command[0] + 0.1, 1.0)
    elif keycode in (glfw.KEY_DOWN, glfw.KEY_KP_4):
        velocity_command[0] = max(velocity_command[0] - 0.1, 0.0)
    elif keycode in (glfw.KEY_RIGHT, glfw.KEY_KP_9):
        velocity_command[2] = min(velocity_command[2] + 0.1, 0.5)
    elif keycode in (glfw.KEY_LEFT, glfw.KEY_KP_3):
        velocity_command[2] = max(velocity_command[2] - 0.1, -0.5)
    elif keycode in (glfw.KEY_X, glfw.KEY_KP_5):
        velocity_command[:] = 0.0
    elif keycode == glfw.KEY_SPACE:
        reset_requested = True
        print("[INFO] Reset requested.")
        return
    else:
        return
    print(f"cmd vx vy wz = {velocity_command}")


def main() -> None:
    global reset_requested, velocity_command

    parser = argparse.ArgumentParser(description="G1 TS-Depth MuJoCo sim2sim (student policy)")
    parser.add_argument("--config", type=str, default="config/g1_ts_depth_sim2sim.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--show-depth", action="store_true", help="Force depth preview on")
    parser.add_argument("--no-show-depth", action="store_true", help="Disable OpenCV depth preview")
    parser.add_argument("--debug-cam-viz", action="store_true", help="Force camera/FOV overlay on")
    parser.add_argument("--no-debug-cam-viz", action="store_true", help="Disable camera/FOV overlay")
    args = parser.parse_args()

    deploy_root = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = deploy_root / args.config
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    policy_path = resolve_policy_path(str(cfg.get("policy_path", "policy/g1_ts_depth_policy.pt")), deploy_root)
    xml_path = Path(cfg["xml_path"])
    if not xml_path.is_file():
        xml_path = deploy_root / cfg["xml_path"]

    sim_dt = float(cfg["simulation_dt"])
    decimation = int(cfg["control_decimation"])
    joint_names: list[str] = cfg["joint_names"]
    kps = np.array(cfg["kps"], dtype=np.float32)
    kds = np.array(cfg["kds"], dtype=np.float32)
    default_joint_pos = np.array(cfg["default_joint_pos"], dtype=np.float32)
    num_actions = int(cfg["num_actions"])
    action_scale = float(cfg["action_scale"])

    s_bav = float(cfg["scale_base_ang_vel"])
    s_jv = float(cfg["scale_joint_vel"])
    s_act = float(cfg["scale_last_action"])
    svc = np.array(cfg["scale_vel_cmd"], dtype=np.float32)

    depth_camera_name = str(cfg.get("depth_camera_name", "depth_cam"))
    depth_H = int(cfg["depth_image_height"])
    depth_W = int(cfg["depth_image_width"])
    dmax = float(cfg["depth_max"])

    gru_num_layers = int(cfg.get("gru_num_layers", 1))
    gru_hidden_size = int(cfg.get("gru_hidden_size", 512))

    if args.no_show_depth:
        show_depth = False
    elif args.show_depth:
        show_depth = True
    else:
        show_depth = bool(cfg.get("show_depth", True))
    depth_display_scale = max(1, int(cfg.get("depth_display_scale", 4)))
    depth_display_window = str(cfg.get("depth_display_window", "g1_ts_depth"))
    depth_preview = DepthPreviewWindow(depth_display_window, depth_display_scale) if show_depth else None

    if args.no_debug_cam_viz:
        debug_cam_viz = False
    elif args.debug_cam_viz:
        debug_cam_viz = True
    else:
        debug_cam_viz = bool(cfg.get("debug_cam_viz", True))
    debug_cam_stride = max(1, int(cfg.get("debug_cam_stride", 4)))
    debug_cam_ray_length = float(cfg.get("debug_cam_ray_length", float(cfg["depth_max"])))

    device = torch.device(args.device)
    policy = torch.jit.load(str(policy_path), map_location=device)
    policy.eval()
    print(f"[INFO] Loaded TorchScript policy from {policy_path}")

    mj_model = mujoco.MjModel.from_xml_path(str(xml_path))
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = sim_dt

    cam_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, depth_camera_name))
    if cam_id < 0:
        raise RuntimeError(
            f"Camera '{depth_camera_name}' not found in {xml_path}. Add a fixed camera under torso_link."
        )

    renderer = mujoco.Renderer(mj_model, height=depth_H, width=depth_W)
    renderer.enable_depth_rendering()
    print(
        f"[INFO] Depth renderer: camera='{depth_camera_name}' "
        f"HxW={depth_H}x{depth_W} fovy={float(mj_model.cam_fovy[cam_id]):.2f} deg "
        f"max_depth={dmax} m"
    )

    mujoco_q_lab: list[int] = []
    mujoco_dof_lab: list[int] = []
    for jn in joint_names:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            raise RuntimeError(f"Joint '{jn}' not found in {xml_path}")
        mujoco_q_lab.append(int(mj_model.jnt_qposadr[jid]) - 7)
        mujoco_dof_lab.append(int(mj_model.jnt_dofadr[jid]) - 6)

    lab_2_mujoco: list[int] = []
    for i in range(1, len(joint_names) + 1):
        name = mj_data.joint(i).name
        if name in joint_names:
            lab_2_mujoco.append(joint_names.index(name))

    initial_qpos = mj_data.qpos.copy()
    initial_qpos[7:] = default_joint_pos[lab_2_mujoco]
    initial_qvel = np.zeros_like(mj_data.qvel)
    mujoco.mj_setState(mj_model, mj_data, initial_qpos, mujoco.mjtState.mjSTATE_QPOS)
    mujoco.mj_forward(mj_model, mj_data)

    action = np.zeros(num_actions, dtype=np.float32)
    lab_idx = np.array(lab_2_mujoco, dtype=np.int64)
    mj_q = np.array(mujoco_q_lab, dtype=np.int64)
    mj_dq = np.array(mujoco_dof_lab, dtype=np.int64)
    counter = 0
    gru_hidden = torch.zeros(gru_num_layers, 1, gru_hidden_size, device=device, dtype=torch.float32)

    with mujoco.viewer.launch_passive(
        mj_model,
        mj_data,
        key_callback=key_callback,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        t0 = time.time()
        try:
            while viewer.is_running() and time.time() - t0 < float(cfg.get("simulation_duration", 600.0)):
                step_start = time.time()

                if reset_requested:
                    with viewer.lock():
                        mujoco.mj_resetData(mj_model, mj_data)
                        mj_data.qpos[:] = initial_qpos
                        mj_data.qvel[:] = initial_qvel
                        mj_data.ctrl[:] = 0.0
                        mujoco.mj_forward(mj_model, mj_data)
                        viewer.user_scn.ngeom = 0
                    velocity_command[:] = 0.0
                    action[:] = 0.0
                    gru_hidden = torch.zeros(
                        gru_num_layers, 1, gru_hidden_size, device=device, dtype=torch.float32
                    )
                    counter = 0
                    reset_requested = False
                    viewer.sync(state_only=True)
                    print("[INFO] Reset to initial state.")
                    continue

                qj = mj_data.qpos[7:]
                dqj = mj_data.qvel[6:]
                target_lab = action * action_scale + default_joint_pos
                tau = pd_control(target_lab[lab_idx], qj, kps[lab_idx], dqj, kds[lab_idx])
                mj_data.ctrl[:] = tau
                mujoco.mj_step(mj_model, mj_data)
                counter += 1

                if counter % decimation == 0:
                    qj = mj_data.qpos[7:]
                    dqj = mj_data.qvel[6:]
                    quat = mj_data.qpos[3:7].astype(np.float32)
                    grav = projected_gravity(quat)
                    bav = ang_vel_body(mj_model, mj_data, body_name="pelvis") * s_bav
                    jpos_rel = (qj[mj_q] - default_joint_pos).astype(np.float32)
                    jvel = (dqj[mj_dq] * s_jv).astype(np.float32)
                    cmd = (velocity_command * svc).astype(np.float32)
                    act_scaled = action * s_act

                    proprio = np.concatenate([bav, grav, cmd, jpos_rel, jvel, act_scaled], axis=0)
                    assert proprio.shape[0] == 96, proprio.shape

                    depth_np = build_depth_image_native(renderer, mj_data, depth_camera_name, dmax)
                    depth_t = torch.from_numpy(depth_np).view(1, 1, depth_H, depth_W).to(device)

                    if depth_preview is not None:
                        depth_preview.show(depth_np)

                    with torch.inference_mode():
                        obs_t = torch.from_numpy(proprio).view(1, -1).to(device=device, dtype=torch.float32)
                        act_t, gru_hidden = run_ts_depth_jit_policy(policy, obs_t, depth_t.float(), gru_hidden)
                        action = act_t.detach().cpu().numpy().astype(np.float32).reshape(-1)

                    if debug_cam_viz:
                        fill_camera_debug_scene(
                            viewer.user_scn,
                            mj_model,
                            mj_data,
                            cam_id,
                            image_h=depth_H,
                            image_w=depth_W,
                            ray_length=debug_cam_ray_length,
                            footprint_stride=debug_cam_stride,
                        )
                    else:
                        viewer.user_scn.ngeom = 0
                    viewer.sync()

                elapsed = time.time() - step_start
                spare = sim_dt - elapsed
                if spare > 0:
                    time.sleep(spare)
        finally:
            if depth_preview is not None:
                depth_preview.close()


if __name__ == "__main__":
    main()
