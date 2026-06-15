"""Generate a MuJoCo terrain XML with multiple terrain types.

Terrain park layout (robot starts at origin, facing +X):

  +X  →  Stairs (up 10 → platform → down 10)
  -X  →  Slope ramp (up → flat → down)
  +Y  →  Rough terrain (random-height blocks)
  -Y  →  Stepping stones (discrete platforms with gaps)

Usage:
    python tools/generate_terrain_xml.py
    python tools/generate_terrain_xml.py --output g1_description/my_terrain.xml
"""

from __future__ import annotations

import argparse
import math
import textwrap


def _stairs_section(
    name_prefix: str,
    x_start: float,
    y_center: float,
    direction: int,
    n_steps: int,
    step_h: float,
    step_d: float,
    width: float,
) -> list[str]:
    """Generate ascending (direction=1) or descending (direction=-1) stair geoms."""
    geoms = []
    hw = width / 2
    for i in range(n_steps):
        step_num = i + 1
        x = x_start + i * step_d + step_d / 2
        if direction == 1:
            h = step_num * step_h
        else:
            h = (n_steps - i) * step_h
        z = h / 2
        geoms.append(
            f'    <geom name="{name_prefix}_{step_num:02d}" type="box" '
            f'pos="{x:.3f} {y_center:.2f} {z:.4f}" '
            f'size="{step_d/2:.3f} {hw:.2f} {h/2:.4f}" material="stair_mat"/>'
        )
    return geoms


def _platform(name: str, x_center: float, y_center: float, length: float, width: float, height: float) -> str:
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{x_center:.3f} {y_center:.2f} {height/2:.4f}" '
        f'size="{length/2:.3f} {width/2:.2f} {height/2:.4f}" material="platform_mat"/>'
    )


def _slope_ramp(
    name: str,
    x_center: float,
    y_center: float,
    length: float,
    width: float,
    angle_deg: float,
    base_z: float = 0.0,
) -> str:
    """A tilted box approximating a slope ramp."""
    angle_rad = math.radians(angle_deg)
    half_len = length / 2
    half_w = width / 2
    thickness = 0.06
    z = base_z + half_len * math.sin(angle_rad) + thickness * math.cos(angle_rad)
    return (
        f'    <geom name="{name}" type="box" '
        f'pos="{x_center:.3f} {y_center:.2f} {z:.4f}" '
        f'euler="0 {-angle_deg:.1f} 0" '
        f'size="{half_len:.3f} {half_w:.2f} {thickness:.3f}" material="slope_mat"/>'
    )


def _rough_terrain(
    name_prefix: str,
    x_start: float,
    y_start: float,
    rows: int,
    cols: int,
    cell_size: float,
    max_height: float,
) -> list[str]:
    """Grid of boxes with pseudo-random heights (deterministic pattern)."""
    geoms = []
    idx = 0
    for r in range(rows):
        for c in range(cols):
            h = max_height * abs(math.sin(r * 3.7 + c * 2.3 + 0.5)) * 0.6 + max_height * 0.1
            h = round(h, 4)
            x = x_start + c * cell_size + cell_size / 2
            y = y_start + r * cell_size + cell_size / 2
            z = h / 2
            hs = cell_size / 2 - 0.005
            geoms.append(
                f'    <geom name="{name_prefix}_{idx:03d}" type="box" '
                f'pos="{x:.3f} {y:.3f} {z:.4f}" '
                f'size="{hs:.4f} {hs:.4f} {h/2:.4f}" material="rough_mat"/>'
            )
            idx += 1
    return geoms


def _stepping_stones(
    name_prefix: str,
    x_start: float,
    y_center: float,
    n_stones: int,
    spacing: float,
    stone_size: float,
    height: float,
    width: float,
) -> list[str]:
    """Row of discrete stepping stone platforms."""
    geoms = []
    hs = stone_size / 2
    for i in range(n_stones):
        x = x_start + i * spacing + spacing / 2
        y_off = 0.08 * math.sin(i * 1.9)
        geoms.append(
            f'    <geom name="{name_prefix}_{i:02d}" type="box" '
            f'pos="{x:.3f} {y_center + y_off:.3f} {height/2:.4f}" '
            f'size="{hs:.3f} {width/2:.3f} {height/2:.4f}" material="stone_mat"/>'
        )
    return geoms


def generate(
    step_h: float = 0.15,
    step_d: float = 0.30,
    n_steps: int = 10,
    stair_width: float = 3.0,
    terrain_clearance: float = 0.25,
    slope_angle: float = 12.0,
    slope_length: float = 4.0,
    rough_max_h: float = 0.12,
    rough_grid: int = 12,
    rough_cell: float = 0.40,
    rough_y0: float = 2.0,
    n_stones: int = 5,
    stone_spacing: float = 0.50,
    stone_size: float = 0.30,
    stone_width_y: float = 3.0,
) -> str:
    lines: list[str] = []

    # ---- +X: Stairs ----
    stair_x0 = 2.0
    up = _stairs_section("stair_up", stair_x0, 0.0, 1, n_steps, step_h, step_d, stair_width)
    plat_x = stair_x0 + n_steps * step_d + 1.0
    plat_h = n_steps * step_h
    plat = _platform("stair_platform", plat_x, 0.0, 2.0, stair_width, plat_h)
    dn_x0 = plat_x + 1.0 + step_d / 2
    down = _stairs_section("stair_dn", dn_x0, 0.0, -1, n_steps, step_h, step_d, stair_width)

    lines.append("    <!-- ===== +X : Stairs (up → platform → down) ===== -->")
    lines.extend(up)
    lines.append(plat)
    lines.extend(down)

    # ---- -X: Slopes ----
    ramp_up_x = -(2.0 + slope_length / 2)
    rise = slope_length * math.tan(math.radians(slope_angle))
    ramp_up = _slope_ramp("slope_up", ramp_up_x, 0.0, slope_length, stair_width, slope_angle)

    flat_x = ramp_up_x - slope_length / 2 - 1.0
    slope_plat = _platform("slope_platform", flat_x, 0.0, 2.0, stair_width, rise)

    ramp_dn_x = flat_x - 1.0 - slope_length / 2
    ramp_dn = _slope_ramp("slope_down", ramp_dn_x, 0.0, slope_length, stair_width, -slope_angle, base_z=rise)

    lines.append("")
    lines.append("    <!-- ===== -X : Slopes (up ramp → platform → down ramp) ===== -->")
    lines.append(ramp_up)
    lines.append(slope_plat)
    lines.append(ramp_dn)

    # ---- +Y: Rough terrain (first row sits fully above stair Y-band ±stair_width/2) ----
    rough_cell_hs = rough_cell / 2 - 0.005
    rough_y_used = max(
        rough_y0,
        0.5 * stair_width + terrain_clearance + rough_cell_hs,
    )
    rough_x0 = -rough_grid * rough_cell / 2
    rough = _rough_terrain("rough", rough_x0, rough_y_used, rough_grid, rough_grid, rough_cell, rough_max_h)

    lines.append("")
    lines.append("    <!-- ===== +Y : Rough terrain (random-height blocks) ===== -->")
    lines.extend(rough)

    # ---- -Y: Stepping stones (placed so boxes do not overlap +X stairs in X or Y) ----
    # Y: north edge of stones must stay below the stair band [-stair_width/2, stair_width/2].
    stone_y_off_amp = 0.08  # must match _stepping_stones lateral wiggle
    stone_y = (
        -0.5 * stair_width
        - terrain_clearance
        - 0.5 * stone_width_y
        - stone_y_off_amp
    )
    # X: east edge of last stone must end before stair_x0 (flat ground strip [0, stair_x0)).
    stone_x0 = (
        stair_x0
        - terrain_clearance
        - 0.5 * stone_size
        - n_stones * stone_spacing
        + 0.5 * stone_spacing
    )
    stones = _stepping_stones(
        "stone", stone_x0, stone_y, n_stones, stone_spacing, stone_size, 0.15, stone_width_y
    )

    lines.append("")
    lines.append("    <!-- ===== -Y : Stepping stones ===== -->")
    lines.extend(stones)

    body = "\n".join(lines)

    xml = textwrap.dedent(f"""\
    <mujoco model="terrain_park">
      <!--
        Multi-terrain park for sim2sim locomotion testing.
        Robot starts at origin (0, 0) on flat ground.

        +X : Stairs (up {n_steps} steps, h={step_h}m, d={step_d}m, width={stair_width}m → platform → down)
        -X : Slope ramps ({slope_angle}° grade, {slope_length}m long)
        +Y : Rough terrain ({rough_grid}×{rough_grid} blocks, max h={rough_max_h}m, y0≥{rough_y_used})
        -Y : Stepping stones ({n_stones} stones, spacing={stone_spacing}m, +X={stone_size}m, Y-width={stone_width_y}m, clearance={terrain_clearance}m)
      -->

      <asset>
        <material name="stair_mat"    rgba="0.55 0.55 0.50 1"/>
        <material name="platform_mat" rgba="0.45 0.45 0.40 1"/>
        <material name="slope_mat"    rgba="0.50 0.58 0.50 1"/>
        <material name="rough_mat"    rgba="0.60 0.52 0.45 1"/>
        <material name="stone_mat"    rgba="0.48 0.50 0.55 1"/>
      </asset>

      <worldbody>
    {body}
      </worldbody>
    </mujoco>
    """)
    return xml


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate MuJoCo terrain park XML")
    parser.add_argument("--output", type=str, default="g1_description/terrain_park.xml")
    parser.add_argument("--step-height", type=float, default=0.15)
    parser.add_argument(
        "--step-depth",
        type=float,
        default=0.30,
        help="Tread depth along +X (meters). Stair width along Y is --stair-width.",
    )
    parser.add_argument("--n-steps", type=int, default=10)
    parser.add_argument(
        "--stair-width",
        type=float,
        default=3.0,
        help="Stair tread width along Y (meters). Also sets slope ramp width.",
    )
    parser.add_argument("--slope-angle", type=float, default=12.0)
    parser.add_argument("--rough-max-height", type=float, default=0.12)
    parser.add_argument(
        "--rough-y0",
        type=float,
        default=2.0,
        help="Desired south edge baseline for rough grid (+Y); auto-raised if needed for clearance.",
    )
    parser.add_argument(
        "--terrain-clearance",
        type=float,
        default=0.25,
        help="Minimum gap (m) between stair band, stones row, and rough grid footprints.",
    )
    parser.add_argument(
        "--stone-width-y",
        type=float,
        default=3.0,
        help="Stepping stone lateral width along Y (meters).",
    )
    parser.add_argument(
        "--stone-size",
        type=float,
        default=0.30,
        help="Stepping stone extent along +X / row direction (meters).",
    )
    parser.add_argument(
        "--n-stones",
        type=int,
        default=5,
        help="Number of stepping stones along +X.",
    )
    args = parser.parse_args()

    xml = generate(
        step_h=args.step_height,
        step_d=args.step_depth,
        n_steps=args.n_steps,
        stair_width=args.stair_width,
        terrain_clearance=args.terrain_clearance,
        slope_angle=args.slope_angle,
        rough_max_h=args.rough_max_height,
        rough_y0=args.rough_y0,
        n_stones=args.n_stones,
        stone_size=args.stone_size,
        stone_width_y=args.stone_width_y,
    )
    with open(args.output, "w") as f:
        f.write(xml)
    print(f"[INFO] Terrain XML written to: {args.output}")


if __name__ == "__main__":
    main()
