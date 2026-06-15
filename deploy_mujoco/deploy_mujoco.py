import time
import yaml
import numpy as np
from scipy.spatial.transform import Rotation
import mujoco
import mujoco.viewer
import torch
import glfw


velocity_command = np.array([1.0, 0.0, 0.0], dtype=np.float32)
reset_requested = False


def key_callback(keycode):
    global reset_requested, velocity_command
    if keycode in (glfw.KEY_UP, glfw.KEY_KP_6):
        velocity_command[0] = np.minimum(velocity_command[0] + 0.2, 3.0)
    elif keycode in (glfw.KEY_DOWN, glfw.KEY_KP_4):
        velocity_command[0] = np.maximum(velocity_command[0] - 0.2, -0.4)
    elif keycode in (glfw.KEY_LEFT, glfw.KEY_KP_8):
        velocity_command[1] = np.minimum(velocity_command[1] + 0.1, 0.5)
    elif keycode in (glfw.KEY_RIGHT, glfw.KEY_KP_2):
        velocity_command[1] = np.maximum(velocity_command[1] - 0.1, -0.5)
    elif keycode in (glfw.KEY_Q, glfw.KEY_KP_9):
        velocity_command[2] = np.minimum(velocity_command[2] + 0.2, 1.0)
    elif keycode in (glfw.KEY_E, glfw.KEY_KP_3):
        velocity_command[2] = np.maximum(velocity_command[2] - 0.2, -1.0)
    elif keycode in (glfw.KEY_X, glfw.KEY_KP_5):
        velocity_command[:] = 0.0
    elif keycode == glfw.KEY_SPACE:
        reset_requested = True
        print("[INFO] Reset requested.")
        return
    else:
        return
    print(velocity_command)


def get_gravity_orientation(quaternion):
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)

    return gravity_orientation


def get_root_local_rot_tan_norm(root_quat):
    rotation = Rotation.from_quat(np.roll(root_quat, -1))
    euler = rotation.as_euler(seq='xyz')
    matrix = (Rotation.from_euler('z', euler[2]).inv() * rotation).as_matrix()
    return np.hstack((matrix[:, 0], matrix[:, 2]))


def get_key_body_pos_b(root_pos, root_quat, key_body_pos_w):
    root_matrix_inv = Rotation.from_quat(np.roll(root_quat, -1)).inv().as_matrix()
    return root_matrix_inv @ (key_body_pos_w - root_pos)


def pd_control(target_q, q, kp, target_dq, dq, kd):
    """Calculates torques from position commands"""
    return (target_q - q) * kp + (target_dq - dq) * kd


if __name__ == '__main__':
    with open("config/g1_amp.yaml", "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    policy_path = config["policy_path"]
    xml_path = config["xml_path"]

    simulation_duration = config["simulation_duration"]
    simulation_dt = config["simulation_dt"]
    control_decimation = config["control_decimation"]

    joint_names = config["joint_names"]
    key_body_names = config["key_body_names"]
    kps = np.array(config["kps"], dtype=np.float32)
    kds = np.array(config["kds"], dtype=np.float32)
    default_joint_pos = np.array(config["default_joint_pos"], dtype=np.float32)

    num_obs = config["num_obs"]
    history_length = config["history_length"]
    base_ang_vel_scale = config["base_ang_vel_scale"]
    root_local_rot_tan_norm_scale = config["root_local_rot_tan_norm_scale"]
    velocity_commands_scale = config["velocity_commands_scale"]
    joint_pos_scale = config["joint_pos_scale"]
    joint_vel_scale = config["joint_vel_scale"]
    action_scale = config["action_scale"]
    key_body_pos_b_scale = config["key_body_pos_b_scale"]

    num_actions = config["num_actions"]
    action_joint_pos_scale = config["action_joint_pos_scale"]

    action = np.zeros(num_actions, dtype=np.float32)
    obs = np.zeros(num_obs * history_length, dtype=np.float32)

    base_ang_vel_obs = np.zeros(3 * history_length, dtype=np.float32)
    root_local_rot_tan_norm_obs = np.zeros(6 * history_length, dtype=np.float32)
    velocity_commands_obs = np.zeros(3 * history_length, dtype=np.float32)
    joint_pos_obs = np.zeros(29 * history_length, dtype=np.float32)
    joint_vel_obs = np.zeros(29 * history_length, dtype=np.float32)
    action_obs = np.zeros(29 * history_length, dtype=np.float32)
    key_body_pos_b_obs = np.zeros(18 * history_length, dtype=np.float32)

    policy = torch.jit.load(policy_path)

    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    mujoco_2_lab = []
    lab_2_mujoco = []
    for joint_name in joint_names:
        mujoco_2_lab.append(mj_data.joint(joint_name).id - 1)
    for i in range(1, 30):
        if mj_data.joint(i).name in joint_names:
            lab_2_mujoco.append(joint_names.index(mj_data.joint(i).name))

    initial_qpos = mj_data.qpos.copy()
    initial_qpos[7:] = default_joint_pos[lab_2_mujoco]
    initial_qvel = np.zeros_like(mj_data.qvel)
    mujoco.mj_setState(mj_model, mj_data, initial_qpos, mujoco.mjtState.mjSTATE_QPOS)
    mujoco.mj_forward(mj_model, mj_data)

    counter = 0
    velocity_command[:] = [1.0, 0.0, 0.0]
    target_dof_pos_lab = np.zeros(29, dtype=np.float32)
    target_dof_pos_lab[:] = default_joint_pos

    current_base_ang_vel_obs = np.zeros(3, dtype=np.float32)
    current_root_local_rot_tan_norm_obs = np.zeros(6, dtype=np.float32)
    current_velocity_commands_obs = np.zeros(3, dtype=np.float32)
    current_joint_pos_obs = np.zeros(29, dtype=np.float32)
    current_joint_vel_obs = np.zeros(29, dtype=np.float32)
    current_action_obs = np.zeros(29, dtype=np.float32)
    current_key_body_pos_b_obs = np.zeros(18, dtype=np.float32)

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=key_callback, show_left_ui=False,
                                      show_right_ui=False) as viewer:
        start = time.time()
        while viewer.is_running() and time.time() - start < 1000.0:
            step_start = time.time()

            if reset_requested:
                with viewer.lock():
                    mujoco.mj_resetData(mj_model, mj_data)
                    mj_data.qpos[:] = initial_qpos
                    mj_data.qvel[:] = initial_qvel
                    mj_data.ctrl[:] = 0.0
                    mujoco.mj_forward(mj_model, mj_data)
                velocity_command[:] = [1.0, 0.0, 0.0]
                action[:] = 0.0
                obs[:] = 0.0
                base_ang_vel_obs[:] = 0.0
                root_local_rot_tan_norm_obs[:] = 0.0
                velocity_commands_obs[:] = 0.0
                joint_pos_obs[:] = 0.0
                joint_vel_obs[:] = 0.0
                action_obs[:] = 0.0
                key_body_pos_b_obs[:] = 0.0
                target_dof_pos_lab[:] = default_joint_pos
                counter = 0
                reset_requested = False
                viewer.sync(state_only=True)
                print("[INFO] Reset to initial state.")
                continue

            qj = mj_data.qpos[7:]
            dqj = mj_data.qvel[6:]

            tau = pd_control(target_dof_pos_lab[lab_2_mujoco], qj, kps[lab_2_mujoco], np.zeros(29),
                             dqj, kds[lab_2_mujoco])

            mj_data.ctrl[:] = tau
            mujoco.mj_step(mj_model, mj_data)

            counter += 1
            if counter % control_decimation == 0:
                qj = mj_data.qpos[7:]
                dqj = mj_data.qvel[6:]
                root_pos = mj_data.qpos[:3]
                root_quat = mj_data.qpos[3:7]
                base_ang_vel = mj_data.qvel[3:6]

                gravity_orientation = get_gravity_orientation(root_quat)
                root_local_rot_tan_norm = get_root_local_rot_tan_norm(root_quat)

                key_body_pos_b = np.zeros(18, dtype=np.float32)
                for i, key_body_name in enumerate(key_body_names):
                    key_body_pos_w = mj_data.body(key_body_name).xpos
                    key_body_pos_b[i * 3: (i + 1) * 3] = get_key_body_pos_b(root_pos, root_quat, key_body_pos_w)

                current_base_ang_vel_obs[:] = base_ang_vel * base_ang_vel_scale
                current_root_local_rot_tan_norm_obs[:] = root_local_rot_tan_norm * root_local_rot_tan_norm_scale
                current_velocity_commands_obs[:] = velocity_command * velocity_commands_scale
                current_joint_pos_obs[:] = qj[mujoco_2_lab] * joint_pos_scale
                current_joint_vel_obs[:] = dqj[mujoco_2_lab] * joint_vel_scale
                current_action_obs[:] = action * action_scale
                current_key_body_pos_b_obs[:] = key_body_pos_b * key_body_pos_b_scale

                base_ang_vel_obs[:] = np.hstack((base_ang_vel_obs[3:], current_base_ang_vel_obs))
                root_local_rot_tan_norm_obs[:] = np.hstack(
                    (root_local_rot_tan_norm_obs[6:], current_root_local_rot_tan_norm_obs))
                velocity_commands_obs[:] = np.hstack((velocity_commands_obs[3:], current_velocity_commands_obs))
                joint_pos_obs[:] = np.hstack((joint_pos_obs[29:], current_joint_pos_obs))
                joint_vel_obs[:] = np.hstack((joint_vel_obs[29:], current_joint_vel_obs))
                action_obs[:] = np.hstack((action_obs[29:], current_action_obs))
                key_body_pos_b_obs[:] = np.hstack((key_body_pos_b_obs[18:], current_key_body_pos_b_obs))

                obs[:] = np.hstack((
                    base_ang_vel_obs,
                    root_local_rot_tan_norm_obs,
                    # velocity_commands_obs,
                    joint_pos_obs,
                    joint_vel_obs,
                    action_obs,
                    key_body_pos_b_obs
                ))
                obs_tensor = torch.from_numpy(obs).unsqueeze(0)
                action[:] = policy(obs_tensor).detach().numpy().squeeze()

                target_dof_pos_lab[:] = action * action_joint_pos_scale + default_joint_pos

                viewer.sync()

                time_until_next_step = mj_model.opt.timestep * control_decimation - (time.time() - step_start)
                if time_until_next_step > 0:
                    time.sleep(time_until_next_step)
