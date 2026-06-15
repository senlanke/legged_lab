#!/usr/bin/env python3
"""MuJoCo sim2sim for Unitree Go2 **TS-Depth** (student policy).

Policy file is loaded exactly like ``deploy_mujoco.py``::

    policy = torch.jit.load(policy_path)

Use a **TorchScript** export whose ``forward`` matches the exporter, typically::

    forward(actor_obs, depth_obs, gru_hidden) -> (actions, gru_hidden_next)

Default checkpoint path: ``policy/go_ts_depth_policy.pt``. GRU shape is configured via ``gru_num_layers`` / ``gru_hidden_size`` in the YAML (defaults match Go2 TS-Depth training).

Dependencies: ``mujoco``, ``numpy``, ``scipy``, ``torch``, ``pyyaml`` — no Isaac Lab / legged_lab.
Optional: ``opencv-python`` — depth preview is **on** by default (same grid as the policy). Use ``--no-show-depth``
or ``show_depth: false`` in YAML to disable.

Example::

    python deploy_mujoco_go2_ts_depth.py --config config/go2_ts_depth_sim2sim.yaml
    python deploy_mujoco_go2_ts_depth.py --config config/go2_ts_depth_sim2sim.yaml --no-show-depth

Depth pipeline matches IsaacLab's ``RayCasterCamera + PinholeCameraPattern``
(``go2_ts_depth_env_cfg.py``) by using MuJoCo's **native perspective camera**:

1. ``go2_description/go2.xml`` defines ``<camera name="depth_cam">`` under the
   ``base`` body. ``pos`` / ``quat`` / ``fovy`` are chosen so the camera frame
   matches the IsaacLab cfg byte-for-byte (OpenGL / MuJoCo / USD camera convention,
   so the same quaternion produces the same physical pose).
2. The deploy script renders depth via ``mujoco.Renderer(model, H, W)`` with
   ``enable_depth_rendering()`` — MuJoCo linearises the OpenGL Z-buffer to metres
   (= IsaacLab's ``distance_to_image_plane``), then we clamp & divide by
   ``max_depth`` to normalise to ``[0, 1]``. Same row-major H×W byte order as
   ``mdp.depth_image_camera``.

Configure image resolution / max depth via YAML (``depth_image_height/width``,
``depth_max``, ``depth_camera_name``). The camera intrinsics live in the XML, so
you can also switch the MuJoCo viewer to ``depth_cam`` for a live preview of
exactly what the policy sees.
"""

from __future__ import annotations

import argparse
import math
import time
import warnings
from pathlib import Path

# TorchScript GRUs traced before export-side ``flatten_parameters()`` can trigger this cuDNN
# notice every forward; re-export with ``scripts/rsl_rl/export_ts_depth_policy.py`` to fix at source.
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

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[misc, assignment]

# --------------------------------------------------------------------------- #
#  Policy observation layout — ``Go2TSDepthObservationsCfg.PolicyCfg`` (45-d)    #
# --------------------------------------------------------------------------- #
# base_ang_vel(3)*0.25 | projected_gravity(3) | velocity_commands(3)*scale |
# joint_pos_rel(12) | joint_vel_rel(12)*0.05 | last_action(12)*0.1
# Joint order must match Isaac articulation (USD BFS: hips → thighs → calves), see YAML.


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Body-frame gravity direction from root quaternion (w,x,y,z)."""
    w, x, y, z = quat_wxyz
    gx = 2.0 * (-z * x + w * y)
    gy = -2.0 * (z * y + w * x)
    gz = 1.0 - 2.0 * (w * w + z * z)
    return np.array([gx, gy, gz], dtype=np.float32)


def ang_vel_body(mj_model: mujoco.MjModel, mj_data: mujoco.MjData, body_name: str = "base") -> np.ndarray:
    """Angular velocity in **body frame** (matches Isaac ``base_ang_vel``).

    For a MuJoCo ``<freejoint/>``, ``qvel[3:6]`` is already the angular velocity
    expressed in the body's local frame (verified vs ``mj_data.cvel[bid][:3]`` which
    is the world-frame counterpart). No extra rotation is needed — applying ``R.T``
    here would double-transform and produce nonsense.

    ``body_name`` / ``mj_model`` kept in the signature for API stability; they are
    unused now but useful if you ever attach the IMU to a non-root body.
    """
    del mj_model, body_name  # see docstring
    return mj_data.qvel[3:6].astype(np.float32)


def _make_terrain_only_option() -> mujoco.MjvOption:
    """Hide the robot from the depth camera so MuJoCo matches IsaacLab's
    ``mesh_prim_paths=["/World/ground"]`` (which only ray-casts against terrain).

    Convention used by ``go2_description``:
    * ``<default class="visual"> group="2"``  — robot meshes (Go2 base, hips, etc.)
    * ``<default class="collision"> group="3"`` — robot collision geoms
    * Ground plane + stairs in ``scene.xml`` have **no** ``group`` attribute → default ``0``.

    So we leave only group ``0`` (terrain) visible to the depth camera. Group ``1``
    is reserved for any additional terrain decorations you might want the camera to
    see (default off — toggle to ``1`` if you add scene props in group 1).
    """
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = 1  # terrain only
    return opt


def build_depth_image_native(
    renderer: mujoco.Renderer,
    mj_data: mujoco.MjData,
    camera_name: str,
    max_depth: float,
    scene_option: mujoco.MjvOption | None = None,
) -> np.ndarray:
    """Perspective depth image from MuJoCo's **native OpenGL depth renderer**.

    Mirrors IsaacLab ``mdp.depth_image_camera`` (which reads
    ``distance_to_image_plane`` from ``RayCasterCamera``) by:

    * Using MuJoCo's perspective camera defined in the model XML
      (``<camera name="depth_cam" ...>`` under ``<body name="base">``). The camera's
      ``pos`` / ``quat`` / ``fovy`` are chosen to match IsaacLab's
      ``RayCasterCameraCfg.OffsetCfg + PinholeCameraPatternCfg`` exactly.
    * Rendering with ``renderer.enable_depth_rendering()`` — MuJoCo linearises the
      OpenGL Z-buffer to *metres along the camera's look axis*, which **is**
      ``distance_to_image_plane`` (NOT the Euclidean ``distance_to_camera``).
    * Hiding the robot via ``scene_option.geomgroup`` (only terrain groups enabled)
      so the camera only "sees" the ground + obstacles — matches IsaacLab's
      ``mesh_prim_paths=["/World/ground"]`` semantics. See
      :func:`_make_terrain_only_option` for the default mask.
    * Sky / out-of-range pixels return non-finite or > ``max_depth`` values, which
      we clip to ``max_depth`` (matching ``depth_clipping_behavior="max"``).
    * Output ``(H, W)`` float32 in ``[0, 1]``: ``clip(depth_m, 0, max_depth) / max_depth``.
      Row-major flatten matches IsaacLab's flat ``(N, H*W)`` tensor that the CNN
      reshapes to ``(N, 1, H, W)``.

    Args:
        renderer: pre-created ``mujoco.Renderer(model, H, W)`` with
            ``enable_depth_rendering()`` already called.
        mj_data: current MuJoCo state (will be passed to ``renderer.update_scene``).
        camera_name: name of the camera defined in the XML (e.g. ``"depth_cam"``).
        max_depth: clip threshold and normaliser (metres).
        scene_option: optional ``MjvOption`` to control which geom groups the camera
            renders. Defaults (``None``) to a fresh ``_make_terrain_only_option()``.
    """
    if scene_option is None:
        scene_option = _make_terrain_only_option()
    renderer.update_scene(mj_data, camera=camera_name, scene_option=scene_option)
    depth_m = renderer.render()  # (H, W) float32 — linear depth in metres
    # MuJoCo returns ``zfar`` (or a very large number) for pixels that hit the sky;
    # also guard against any rare non-finite values.
    depth_m = np.where(np.isfinite(depth_m), depth_m, max_depth)
    return (np.clip(depth_m, 0.0, max_depth) / max_depth).astype(np.float32)


# ----------------------------------------------------------------------------- #
#  Camera debug overlay (position marker + FOV frustum + ground footprint)      #
# ----------------------------------------------------------------------------- #
# Terrain-only group mask reused by ``mj_ray`` so the footprint markers land on
# the ground / stairs (group 0) instead of any robot geom (groups 2 / 3).
_TERRAIN_GROUPMASK = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)

# Defaults for the visual overlay — kept module-level so callers can tweak them.
_DEBUG_RGBA_CAM = np.array([1.0, 0.85, 0.10, 0.95], dtype=np.float32)      # yellow sphere @ camera
_DEBUG_RGBA_FRUSTUM = np.array([1.0, 0.85, 0.10, 0.70], dtype=np.float32)  # yellow FOV wireframe
_DEBUG_RGBA_HIT = np.array([1.0, 0.00, 0.00, 0.92], dtype=np.float32)      # red dots @ terrain hits


def fill_camera_debug_scene(
    scn: mujoco.MjvScene,
    mj_model: mujoco.MjModel,
    mj_data: mujoco.MjData,
    cam_id: int,
    image_h: int,
    image_w: int,
    *,
    ray_length: float,
    footprint_stride: int = 4,
    sphere_radius_cam: float = 0.025,
    sphere_radius_hit: float = 0.018,
    line_width: float = 2.0,
    rgba_cam: np.ndarray = _DEBUG_RGBA_CAM,
    rgba_frustum: np.ndarray = _DEBUG_RGBA_FRUSTUM,
    rgba_hit: np.ndarray = _DEBUG_RGBA_HIT,
) -> None:
    """Draw the depth camera as a yellow wireframe frustum + a sparse grid of red
    ground-hit markers showing exactly **where each pixel of the depth image lands**.

    The overlay has three parts (all overwritten every frame):

    1. **Yellow sphere** at the camera's optical center (= ``mj_data.cam_xpos``).
    2. **Yellow frustum** — 4 edges from the optical center to the image-plane
       corners at distance ``ray_length`` (typically ``depth_max``), plus 4 closing
       edges around the far image plane.
    3. **Red spheres** at the first terrain hit (group-0 mask via ``mj_ray``) for
       a strided subset of pinhole pixels. Same intrinsics as ``mujoco.Renderer``,
       so these dots land on the **same physical points** the policy reads from
       the depth image.

    ``footprint_stride`` controls dot density (e.g. ``4`` ≈ 75 dots for 30×40).
    """
    scn.ngeom = 0

    # --- Camera world pose ------------------------------------------------- #
    pos_w = mj_data.cam_xpos[cam_id].astype(np.float64)
    R_cw = mj_data.cam_xmat[cam_id].reshape(3, 3)  # camera→world rotation

    mat_id = np.eye(3, dtype=np.float64).reshape(9, 1)
    zero_size = np.zeros(3, dtype=np.float64)
    rgba_cam_a = np.asarray(rgba_cam, dtype=np.float32).reshape(4, 1)
    rgba_fru_a = np.asarray(rgba_frustum, dtype=np.float32).reshape(4, 1)
    rgba_hit_a = np.asarray(rgba_hit, dtype=np.float32).reshape(4, 1)
    sz_cam = np.array([sphere_radius_cam, 0.0, 0.0], dtype=np.float64)
    sz_hit = np.array([sphere_radius_hit, 0.0, 0.0], dtype=np.float64)

    # 1. Camera position sphere.
    if scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_SPHERE, sz_cam, pos_w.reshape(3, 1), mat_id, rgba_cam_a
        )
        scn.ngeom += 1

    # --- FOV half-extents in the camera local (OpenGL) frame --------------- #
    # MuJoCo's ``cam_fovy`` is the **vertical** FOV in degrees; HFOV follows the
    # image aspect ratio (= W/H).
    fovy_rad = math.radians(float(mj_model.cam_fovy[cam_id]))
    half_v = math.tan(fovy_rad / 2.0)
    half_h = half_v * (float(image_w) / float(image_h))

    # OpenGL camera frame: +X right, +Y up, -Z look. Unit ray at ``z = -1``:
    #   corner = (±half_h, ±half_v, -1)  (top-left, top-right, bot-right, bot-left).
    corners_cam = np.array(
        [
            [-half_h, +half_v, -1.0],  # top-left
            [+half_h, +half_v, -1.0],  # top-right
            [+half_h, -half_v, -1.0],  # bottom-right
            [-half_h, -half_v, -1.0],  # bottom-left
        ],
        dtype=np.float64,
    )
    norms = np.linalg.norm(corners_cam, axis=1, keepdims=True)
    corner_dirs_world = (corners_cam / norms) @ R_cw.T  # (4, 3) world-frame unit dirs
    far_corners_w = pos_w[np.newaxis, :] + corner_dirs_world * float(ray_length)

    # 2a. Lines from optical center to each far-plane corner.
    for c_w in far_corners_w:
        if scn.ngeom >= scn.maxgeom:
            return
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_LINE, zero_size,
            np.zeros((3, 1), dtype=np.float64), mat_id, rgba_fru_a,
        )
        mujoco.mjv_connector(
            g, mujoco.mjtGeom.mjGEOM_LINE, float(line_width),
            pos_w.reshape(3, 1), c_w.reshape(3, 1),
        )
        scn.ngeom += 1

    # 2b. 4 closing edges around the far-plane rectangle.
    for i in range(4):
        if scn.ngeom >= scn.maxgeom:
            return
        a = far_corners_w[i]
        b = far_corners_w[(i + 1) % 4]
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            g, mujoco.mjtGeom.mjGEOM_LINE, zero_size,
            np.zeros((3, 1), dtype=np.float64), mat_id, rgba_fru_a,
        )
        mujoco.mjv_connector(
            g, mujoco.mjtGeom.mjGEOM_LINE, float(line_width),
            a.reshape(3, 1), b.reshape(3, 1),
        )
        scn.ngeom += 1

    # --- 3. Sparse depth-image footprint ----------------------------------- #
    # For each sampled pinhole pixel, compute its world-frame ray and cast against
    # group-0 only (terrain). The math matches IsaacLab's ``pinhole_camera_pattern``
    # — pixel-center sampling with ``+0.5`` offset.
    st = max(1, int(footprint_stride))
    geomid_buf = np.zeros(1, dtype=np.int32)
    for v in range(0, image_h, st):
        for u in range(0, image_w, st):
            if scn.ngeom >= scn.maxgeom:
                return
            x_cam = ((2.0 * (u + 0.5) / image_w) - 1.0) * half_h
            y_cam = (1.0 - (2.0 * (v + 0.5) / image_h)) * half_v
            d_cam = np.array([x_cam, y_cam, -1.0], dtype=np.float64)
            d_cam /= np.linalg.norm(d_cam)
            d_world = R_cw @ d_cam
            t = mujoco.mj_ray(
                mj_model, mj_data, pos_w, d_world,
                geomgroup=_TERRAIN_GROUPMASK, flg_static=1,
                bodyexclude=-1, geomid=geomid_buf,
            )
            if t < 0 or not np.isfinite(t):
                continue
            hit = pos_w + d_world * float(t)
            g = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(
                g, mujoco.mjtGeom.mjGEOM_SPHERE, sz_hit,
                hit.reshape(3, 1), mat_id, rgba_hit_a,
            )
            scn.ngeom += 1


def render_depth_preview(depth_norm: np.ndarray, scale: int) -> np.ndarray:
    """Render normalized depth ``[0,1]`` (ny×nx float32) to single-channel uint8 (near=white, far=black)."""
    d = np.clip(depth_norm.astype(np.float64), 0.0, 1.0)
    gray = (d * 255.0).astype(np.uint8)
    if scale != 1:
        h, w = gray.shape[:2]
        if cv2 is not None:
            gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        else:
            gray = np.repeat(np.repeat(gray, scale, axis=0), scale, axis=1)
    return gray


class DepthPreviewWindow:
    """Small depth preview window with a Tk fallback for headless OpenCV wheels."""

    def __init__(self, window_name: str, scale: int) -> None:
        self.window_name = window_name
        self.scale = scale
        self.backend: str | None = None
        self._tk_root = None
        self._tk_label = None
        self._tk_image = None

    def show(self, depth_norm: np.ndarray) -> None:
        preview = render_depth_preview(depth_norm, self.scale)

        if self.backend in (None, "cv2") and cv2 is not None:
            try:
                cv2.imshow(self.window_name, preview)
                cv2.waitKey(1)
                self.backend = "cv2"
                return
            except cv2.error as exc:
                if self.backend == "cv2":
                    raise
                print(
                    "[WARN] OpenCV HighGUI is unavailable; using Tk depth preview instead "
                    f"({exc})."
                )

        self._show_tk(preview)
        self.backend = "tk"

    def _show_tk(self, preview: np.ndarray) -> None:
        try:
            from PIL import Image, ImageTk
            import tkinter as tk
        except ImportError as exc:
            raise RuntimeError(
                "Depth preview needs either OpenCV HighGUI or tkinter + Pillow. "
                "Install Pillow/tkinter or replace opencv-python-headless with opencv-python."
            ) from exc

        if self._tk_root is None:
            self._tk_root = tk.Tk()
            self._tk_root.title(self.window_name)
            self._tk_label = tk.Label(self._tk_root, borderwidth=0)
            self._tk_label.pack()

        image = Image.fromarray(preview)
        self._tk_image = ImageTk.PhotoImage(image=image)
        self._tk_label.configure(image=self._tk_image)
        self._tk_root.update_idletasks()
        self._tk_root.update()

    def close(self) -> None:
        if self.backend == "cv2" and cv2 is not None:
            try:
                cv2.destroyWindow(self.window_name)
            except cv2.error:
                pass
        if self._tk_root is not None:
            try:
                self._tk_root.destroy()
            except Exception:
                pass
            self._tk_root = None
            self._tk_label = None
            self._tk_image = None


def pd_control(target_q: np.ndarray, q: np.ndarray, kp: np.ndarray, dq: np.ndarray, kd: np.ndarray) -> np.ndarray:
    return (target_q - q) * kp - dq * kd


def resolve_policy_path(policy_path: str, deploy_root: Path) -> Path:
    p = Path(policy_path)
    if p.is_file():
        return p.resolve()
    cand = deploy_root / policy_path
    if cand.is_file():
        return cand.resolve()
    raise FileNotFoundError(f"Policy not found: {policy_path} (tried {cand})")


def run_ts_depth_jit_policy(
    policy: torch.jit.ScriptModule,
    obs_t: torch.Tensor,
    depth_t: torch.Tensor,
    gru_hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Call JIT ``TSDepthPolicyExporter``: ``forward(obs, depth_obs, gru_hidden) -> (actions, new_gru_hidden)``."""
    out = policy(obs_t, depth_t, gru_hidden)
    if isinstance(out, tuple):
        return out[0], out[1]
    raise RuntimeError("Expected policy to return (actions, gru_hidden); got a single tensor")


velocity_command = np.zeros(3, dtype=np.float32)
reset_requested = False


def key_callback(keycode: int) -> None:
    """Velocity command keys — bounds match IsaacLab ``Go2TSDepthEnvCfg.commands``:

    * Up/Down or KP_6/KP_4     → ``vx`` in ``[0, 1.5]`` (Go2 training: forward-only, curriculum widens)
    * Right/Left or KP_9/KP_3  → ``wz`` in ``[-1, 1]`` (heading-controller output range during training)
    * X or KP_5                → zero out all commands
    * Space                    → reset simulation to the initial state
    * ``vy`` keys are **disabled** because Go2 was trained with ``lin_vel_y=(0, 0)`` —
      lateral commands are OOD and the policy may behave erratically.
    """
    global reset_requested, velocity_command
    if keycode in (glfw.KEY_UP, glfw.KEY_KP_6):
        velocity_command[0] = min(velocity_command[0] + 0.1, 1.5)
    elif keycode in (glfw.KEY_DOWN, glfw.KEY_KP_4):
        velocity_command[0] = max(velocity_command[0] - 0.1, 0.0)
    elif keycode in (glfw.KEY_RIGHT, glfw.KEY_KP_9):
        velocity_command[2] = min(velocity_command[2] + 0.1, 1.0)
    elif keycode in (glfw.KEY_LEFT, glfw.KEY_KP_3):
        velocity_command[2] = max(velocity_command[2] - 0.1, -1.0)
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

    parser = argparse.ArgumentParser(description="Go2 TS-Depth MuJoCo sim2sim (student policy)")
    parser.add_argument("--config", type=str, default="config/go2_ts_depth_sim2sim.yaml")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--show-depth",
        action="store_true",
        help="Force depth preview on (default: on; overrides YAML if false)",
    )
    parser.add_argument("--no-show-depth", action="store_true", help="Disable OpenCV depth preview")
    parser.add_argument(
        "--debug-cam-viz",
        action="store_true",
        help="Force the in-viewer camera+FOV+footprint overlay on (default: on; overrides YAML if false)",
    )
    parser.add_argument(
        "--no-debug-cam-viz",
        action="store_true",
        help="Disable the in-viewer camera+FOV+footprint overlay",
    )
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = Path(__file__).resolve().parent / args.config
    with open(cfg_path, "r") as f:
        cfg = yaml.safe_load(f)

    deploy_root = Path(__file__).resolve().parent
    policy_path = resolve_policy_path(str(cfg.get("policy_path", "policy/go_ts_depth_policy.pt")), deploy_root)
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

    # Native perspective depth camera — geometry (pos/quat/fovy) lives in the XML
    # (``go2_description/go2.xml::<camera name="depth_cam">``); the YAML only sets the
    # resolution / clipping range so this script can keep IsaacLab parity by editing one
    # file (the env cfg) and re-syncing the XML camera fields manually if needed.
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
    depth_display_window = str(cfg.get("depth_display_window", "go2_ts_depth"))
    depth_preview = DepthPreviewWindow(depth_display_window, depth_display_scale) if show_depth else None

    # In-viewer overlay: yellow camera + FOV frustum + red ground footprint dots.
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

    # Sanity-check the camera exists in the XML — fail fast with an actionable message.
    cam_id = int(mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_CAMERA, depth_camera_name))
    if cam_id < 0:
        raise RuntimeError(
            f"Camera '{depth_camera_name}' not found in {xml_path}. "
            f"Add ``<camera name=\"{depth_camera_name}\" pos=\"...\" quat=\"...\" fovy=\"...\"/>`` "
            "under the ``<body name=\"base\">`` element to match IsaacLab's ``depth_scanner``."
        )

    # Offscreen depth renderer. ``enable_depth_rendering()`` switches ``render()`` to
    # return **linear depth in metres** (= ``distance_to_image_plane`` in IsaacLab
    # terms) instead of an RGB uint8 buffer.
    renderer = mujoco.Renderer(mj_model, height=depth_H, width=depth_W)
    renderer.enable_depth_rendering()
    # Cache the "terrain only" geom-group filter so the depth camera does **not**
    # see the robot itself (IsaacLab parity — ``mesh_prim_paths=["/World/ground"]``).
    depth_scene_opt = _make_terrain_only_option()
    print(
        f"[INFO] Depth renderer: camera='{depth_camera_name}' "
        f"H×W={depth_H}×{depth_W} fovy={float(mj_model.cam_fovy[cam_id]):.2f}° "
        f"max_depth={dmax} m"
    )

    mujoco_q_lab: list[int] = []
    mujoco_dof_lab: list[int] = []
    for jn in joint_names:
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jn)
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
    # GRU state for depth-history encoder (matches training ``rnn_hidden_size``, batch=1).
    gru_hidden = torch.zeros(gru_num_layers, 1, gru_hidden_size, device=device, dtype=torch.float32)

    # Loop structure:
    #   * Every iteration   → 1× ``mj_step`` + PD (200 Hz physics, paced to real time)
    #   * Every ``decimation`` iters → 1× policy + depth + viewer update (50 Hz)
    # ``time.sleep(sim_dt - elapsed)`` paces each iter to ``sim_dt`` real seconds so
    # the viewer plays back at **1× real-time** speed.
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

                # ---- 200 Hz physics + PD ----
                qj = mj_data.qpos[7:]
                dqj = mj_data.qvel[6:]
                target_lab = action * action_scale + default_joint_pos
                tau = pd_control(
                    target_lab[lab_idx], qj, kps[lab_idx], dqj, kds[lab_idx]
                )
                mj_data.ctrl[:] = tau
                mujoco.mj_step(mj_model, mj_data)
                counter += 1

                # ---- 50 Hz: policy + depth + viewer (shared decimation gate) ----
                if counter % decimation == 0:
                    qj = mj_data.qpos[7:]
                    dqj = mj_data.qvel[6:]
                    quat = mj_data.qpos[3:7].astype(np.float32)
                    grav = projected_gravity(quat)
                    bav = ang_vel_body(mj_model, mj_data) * s_bav
                    jpos_rel = (qj[mj_q] - default_joint_pos).astype(np.float32)
                    jvel = (dqj[mj_dq] * s_jv).astype(np.float32)
                    cmd = (velocity_command * svc).astype(np.float32)
                    act_scaled = action * s_act

                    proprio = np.concatenate([bav, grav, cmd, jpos_rel, jvel, act_scaled], axis=0)
                    assert proprio.shape[0] == 45, proprio.shape

                    # ``depth_np`` is ``(H, W)`` float32 in ``[0, 1]``; row-major flatten
                    # matches IsaacLab's flat ``(N, H*W)`` that the CNN reshapes to
                    # ``(N, depth_C=1, depth_H=H, depth_W=W)``.
                    depth_np = build_depth_image_native(
                        renderer, mj_data, depth_camera_name, dmax, scene_option=depth_scene_opt
                    )
                    depth_t = torch.from_numpy(depth_np).view(1, 1, depth_H, depth_W).to(device)

                    if depth_preview is not None:
                        depth_preview.show(depth_np)

                    with torch.inference_mode():
                        obs_t = torch.from_numpy(proprio).view(1, -1).to(device=device, dtype=torch.float32)
                        depth_t = depth_t.to(dtype=torch.float32)
                        act_t, gru_hidden = run_ts_depth_jit_policy(policy, obs_t, depth_t, gru_hidden)
                        action = act_t.detach().cpu().numpy().astype(np.float32).reshape(-1)

                    # Viewer overlay (yellow cam + FOV frustum + red ground footprint).
                    # The MuJoCo viewer can also preview the depth camera directly:
                    # Tab → Rendering → Camera → pick ``depth_cam``.
                    if debug_cam_viz:
                        fill_camera_debug_scene(
                            viewer.user_scn, mj_model, mj_data, cam_id,
                            image_h=depth_H, image_w=depth_W,
                            ray_length=debug_cam_ray_length,
                            footprint_stride=debug_cam_stride,
                        )
                    else:
                        viewer.user_scn.ngeom = 0
                    viewer.sync()

                # ---- Pace each iteration to ``sim_dt`` (200 Hz, 1× real-time) ----
                elapsed = time.time() - step_start
                spare = sim_dt - elapsed
                if spare > 0:
                    time.sleep(spare)
        finally:
            if depth_preview is not None:
                depth_preview.close()


if __name__ == "__main__":
    main()
