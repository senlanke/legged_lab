# deploy_mujoco 使用说明

这个目录用于把训练好的 TorchScript 策略部署到 MuJoCo 中做 sim2sim。

## 常用启动命令

G1 TS-Depth:

```bash
python deploy_mujoco/deploy_mujoco_g1_ts_depth.py
```

指定配置:

```bash
python deploy_mujoco/deploy_mujoco_g1_ts_depth.py --config config/g1_ts_depth_sim2sim.yaml
```

Go2 TS-Depth:

```bash
python deploy_mujoco/deploy_mujoco_go2_ts_depth.py --config config/go2_ts_depth_sim2sim.yaml
```

## G1/Go2 TS-Depth 控制按键

窗口焦点需要在 MuJoCo viewer 上。

| 按键 | 功能 |
| --- | --- |
| ↑ | 增加前进速度 `vx` |
| ↓ | 降低前进速度 `vx` |
| → | 增加转向角速度 `wz` |
| ← | 降低转向角速度 `wz` |
| X | 速度命令清零 |
| Space | 复位到初始状态 |

TS-Depth 策略是 forward-only，没有横向速度 `vy` 控制。

## 普通 G1 / DWAQ 控制按键

`deploy_mujoco.py` 和 `deploy_mujoco_dwaq.py` 支持横向速度:

| 按键 | 功能 |
| --- | --- |
| ↑ / ↓ | 控制前后速度 `vx` |
| ← / → | 控制横向速度 `vy` |
| Q / E | 控制转向角速度 `wz` |
| X | 速度命令清零 |
| Space | 复位到初始状态 |

## sim2sim 控制流程

策略不直接输出力矩。策略输出的是关节目标位置的偏移量 `action`，脚本再通过 PD 控制器转换成 MuJoCo actuator 的力矩:

```python
target_q = default_joint_pos + action_scale * action
tau = kp * (target_q - q) - kd * dq
mj_data.ctrl[:] = tau
mujoco.mj_step(mj_model, mj_data)
```

G1 TS-Depth 默认配置:

```yaml
simulation_dt: 0.005
control_decimation: 4
```

也就是:

- MuJoCo 物理仿真频率: 200 Hz
- 策略推理频率: 50 Hz
- PD 力矩控制: 每个物理步执行一次

策略输入包括:

- base 角速度
- projected gravity
- 速度命令 `vx, vy, wz`
- 关节位置偏差
- 关节速度
- 上一次 action
- 深度图
- GRU hidden state

## 深度预览

TS-Depth 脚本默认显示策略看到的深度图。

当前环境如果安装的是 `opencv-python-headless`，OpenCV 的 `cv2.imshow()` 没有 GUI 后端，会报类似:

```text
OpenCV ... The function is not implemented ... cvShowImage
```

脚本会自动切到 `tkinter + Pillow` 显示深度窗口。你的 `lab` 环境已经确认有 `tkinter` 和 `Pillow`，所以可以正常预览。

如果不想显示深度图，可以加:

```bash
python deploy_mujoco/deploy_mujoco_g1_ts_depth.py --no-show-depth
```

## 复位逻辑

按 `Space` 会复位到初始状态。复位时会:

- 调用 `mujoco.mj_resetData()`
- 恢复初始 `qpos`
- 清零 `qvel`
- 清零 `ctrl`
- 清零速度命令
- 清零上一帧 action
- 清零控制计数器
- 对 TS-Depth 策略重新创建 GRU hidden state
- 清掉 viewer 中的调试几何

注意: GRU hidden state 不能用 `gru_hidden.zero_()` 原地清零，因为策略在 `torch.inference_mode()` 下返回的 hidden 可能是 inference tensor。脚本里通过重新创建 `torch.zeros(...)` 来避免这个问题。

修改 MuJoCo 状态时使用了:

```python
with viewer.lock():
    ...
```

这样可以避免 MuJoCo viewer 线程和仿真主循环同时读写 `mj_data`。




