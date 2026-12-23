"""End-to-end reproduction of a multi-robot array with suction cups.

Pipeline:
  1. Build a 2-cable logarithmic-spiral "unit" (the rightmost / smallest one)
     using the same polygon construction as DesignTool.py.
  2. Extrude it into a 3D solid via CadQuery and export ``baselink.stl``.
  3. Call ``xml_generator.generate_mujoco_xml`` to make ``robot.xml`` that
     stacks N copies of the unit along +Z with hinge joints and 2-cable
     tendons.
  4. Call ``generate_array.build_array`` to place ``count`` copies of the
     robot on a ring around a base body, with the optional suction-cup
     payload attached to every robot's tip.

The defaults match DesignTool.py's ``Params()`` so a fresh run reproduces
the canonical 6-arm array.

Run from the repo root:

    .\\design-tool\\.venv\\Scripts\\python extensions\\multi-robot-array\\reproduce_array.py
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Tuple

# Make the design-tool package importable
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]  # .../extensions/multi-robot-array -> .../Open-Spiral-Robots
DESIGN_TOOL = REPO_ROOT / "design-tool"
sys.path.insert(0, str(DESIGN_TOOL))
sys.path.insert(0, str(HERE))  # so we can also import generate_array by name

# Reuse the design tool's geometry helpers so the polygons match the GUI
from DesignTool import (  # noqa: E402
    Params,
    _build_polar_units,
    _build_unfold_polygons,
    _line_segment_intersection,
)

from xml_generator import generate_mujoco_xml  # noqa: E402
from generate_array import build_array  # noqa: E402


Point2D = Tuple[float, float]


@dataclass
class RobotSpec:
    a: float = 4.95
    b: float = 0.1764
    dtheta_deg: int = 30
    theta_max_pi: float = 6.0
    p: float = 0.5
    extrusion: float = 1.0
    cone_angle1: float = 5.0
    tip_hole_pos: float = 50.0
    tip_hole_size: float = 1.4
    base_hole_pos: float = 90.0
    base_hole_size: float = 3.0
    two_cable: bool = True
    num_cables: int = 3
    sim_stiffness: float = 5.0
    sim_damping: float = 0.2
    gravity: float = 0.0


def build_robot(spec: RobotSpec, out_dir: Path) -> Tuple[Path, float, float, int, Tuple[float, float, float, float]]:
    """Generate ``baselink.stl`` + ``robot.xml`` for the given spec.

    Returns:
        (xml_path, robot_length, unit_height, num_units, site_points)
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    turns = max(0.5, spec.theta_max_pi / 2.0)
    # First compute the number of units from the polar sampling, then build
    # the unfold polygons (matching the GUI's pipeline in DesignTool.update_2d).
    _theta_vals, _r_vals, _rc_vals, _units_primary, _units_mirror, unit_count = _build_polar_units(
        a=spec.a,
        b=spec.b,
        dtheta_deg=spec.dtheta_deg,
        turns=turns,
        p=spec.p,
    )
    if unit_count <= 0:
        raise RuntimeError("Failed to compute the number of spiral units.")
    primary, mirror = _build_unfold_polygons(
        a=spec.a,
        b=spec.b,
        dtheta_deg=spec.dtheta_deg,
        p=spec.p,
        turns=turns,
        unit_count=unit_count,
    )
    if not primary:
        raise RuntimeError("Failed to build unfold polygons.")
    num_units = len(primary)
    robot_length = max(x for x, _y in primary[-1])
    base_size = 2.0 * max(y for _x, y in primary[-1])
    tip_size = 2.0 * max(y for _x, y in primary[0])

    # Build the rightmost unit as a CadQuery solid (same code path as
    # DesignTool.export_xml)
    import cadquery as cq

    right_primary = primary[-1]
    right_mirror = mirror[-1] if mirror else None
    thickness = max(0.1, spec.extrusion)
    solid = None
    for poly in (right_primary, right_mirror):
        if not poly:
            continue
        wp = cq.Workplane("XY").polyline(poly).close().extrude(thickness / 2.0, both=True)
        solid = wp if solid is None else solid.union(wp)
    if solid is None:
        raise RuntimeError("Failed to build unit solid.")

    # Cone1 cut (small wedge to ease the robot into a shell)
    cone1 = spec.cone_angle1
    if robot_length > 1e-6 and cone1 > 1e-6:
        alpha = -math.radians(cone1 * 0.5)
        try:
            base_x = solid.val().BoundingBox().xmax
        except Exception:
            base_x = robot_length
        half_z = thickness * 0.5
        extent = max(robot_length, base_size, thickness) * 10.0
        n1 = (math.sin(alpha), 0.0, math.cos(alpha))
        n2 = (math.sin(alpha), 0.0, -math.cos(alpha))

        def _cut_halfspace(workpiece, origin, normal):
            box = cq.Workplane("XY").box(extent, extent, extent, centered=(True, True, True))
            angle = math.degrees(math.atan2(normal[0], normal[2]))
            box = box.rotate((0, 0, 0), (0, 1, 0), angle)
            box = box.translate((
                origin[0] + normal[0] * (extent / 2.0),
                origin[1] + normal[1] * (extent / 2.0),
                origin[2] + normal[2] * (extent / 2.0),
            ))
            return workpiece.cut(box)

        solid = _cut_halfspace(solid, (base_x, 0.0, half_z), n1)
        solid = _cut_halfspace(solid, (base_x, 0.0, -half_z), n2)

    # Match DesignTool: translate along -x by robot_length, then rotate about Y
    # by 90 deg so the chain grows along +Z in the STL.
    solid = solid.translate((-robot_length, 0.0, 0.0))
    solid = solid.rotate((0, 0, 0), (0, 1, 0), 90)

    stl_name = "baselink.stl"
    stl_path = out_dir / stl_name
    cq.exporters.export(solid.val(), str(stl_path))

    # Compute unit height from the rightmost quad
    unit_height = 0.0
    pts = [p for p in primary[-1] if abs(p[1]) < 1e-6]
    if len(pts) >= 2:
        unit_height = abs(pts[1][0] - pts[0][0])
    else:
        unit_height = abs(primary[-1][2][0] - primary[-1][3][0])
    unit_height = max(1e-6, unit_height)

    # Compute cable site points (where the tendons anchor at the tip/base
    # of the rightmost unit). Mirrors DesignTool.export_xml.
    site_points: Tuple[float, float, float, float] | None = None
    last_poly = primary[-1]
    if len(last_poly) >= 4:
        p0_line = (0.0, spec.tip_hole_pos * tip_size * 0.5)
        p1_line = (robot_length, spec.base_hole_pos * base_size * 0.5)
        dx = p1_line[0] - p0_line[0]
        dy = p1_line[1] - p0_line[1]
        if abs(dx) < 1e-9 and abs(dy) < 1e-9:
            dx, dy = 1.0, 0.0
        length = (dx * dx + dy * dy) ** 0.5
        dx /= length
        dy /= length
        L = 1e6
        line_a = (p0_line[0] - dx * L, p0_line[1] - dy * L)
        line_b = (p0_line[0] + dx * L, p0_line[1] + dy * L)
        left_edge = (last_poly[3], last_poly[0])
        right_edge = (last_poly[2], last_poly[1])
        left_hit = _line_segment_intersection(line_a, line_b, left_edge[0], left_edge[1])
        right_hit = _line_segment_intersection(line_a, line_b, right_edge[0], right_edge[1])
        if left_hit and right_hit:
            site_points = (left_hit[0], left_hit[1], right_hit[0], right_hit[1])
        else:
            x1 = left_edge[0][0]
            x2 = right_edge[0][0]
            if abs(p1_line[0] - p0_line[0]) < 1e-9:
                y1 = p0_line[1]
                y2 = p1_line[1]
            else:
                slope = (p1_line[1] - p0_line[1]) / (p1_line[0] - p0_line[0])
                y1 = p0_line[1] + slope * (x1 - p0_line[0])
                y2 = p0_line[1] + slope * (x2 - p0_line[0])
            site_points = (x1, y1, x2, y2)

    cable_mode = 2 if spec.two_cable else max(3, int(spec.num_cables))
    gamma = math.exp(spec.b * math.radians(spec.dtheta_deg))
    joint_type = "hinge" if spec.two_cable else "ball"
    xml_path = out_dir / "robot.xml"
    generate_mujoco_xml(
        xml_path,
        stl_name=stl_name,
        unit_height=unit_height,
        scale=gamma,
        num_units=num_units,
        joint_type=joint_type,
        joint_limit_deg=spec.dtheta_deg,
        robot_length=robot_length,
        site_points=site_points,
        cable_mode=cable_mode,
        joint_stiffness=spec.sim_stiffness,
        joint_damping=spec.sim_damping,
        gravity=spec.gravity,
        joint_angles=None,
        bend_dir_deg=0.0,
        extrusion_depth=(thickness if spec.two_cable else 0.0),
        tendon_configs=None,
    )
    return xml_path, robot_length, unit_height, num_units, site_points


def reproduce(
    output_dir: Path | None = None,
    count: int = 6,
    offset_y_mm: float = 80.0,
    base_rot_deg: float = 0.0,
    tilt_x_deg: float = -30.0,
    suction_radius_mm: float = 12.0,
    suction_height_mm: float = 4.0,
    suction_offset_mm: float = 0.0,
) -> dict:
    """Run the full reproduction. Returns a dict with all output paths."""
    spec = RobotSpec()
    if output_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = HERE / "output" / f"repro_{ts}"

    robot_dir = output_dir / "robot"
    robot_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/3] Building robot in: {robot_dir}")
    robot_xml, robot_length, unit_height, num_units, site_points = build_robot(spec, robot_dir)
    print(f"      robot_length={robot_length:.2f} mm, unit_height={unit_height:.2f} mm,"
          f" num_units={num_units}, site_points={site_points}")

    print(f"[2/3] Building {count}-robot array with suction cups ...")
    array_xml = output_dir / "robot_array.xml"
    # Scale the suction cup to about 1.2 * the tip diameter for a visible cap.
    # The tip diameter in mm ~= 2 * tip_size; we approximate tip_size = site
    # y-range, but a fixed value is fine for the canonical design.
    if suction_radius_mm is None or suction_radius_mm <= 0:
        suction_radius_mm = 12.0
    if suction_height_mm is None or suction_height_mm <= 0:
        suction_height_mm = 4.0
    build_array(
        input_xml=robot_xml,
        output_xml=array_xml,
        offset_y_mm=offset_y_mm,
        count=count,
        base_rot_deg=base_rot_deg,
        tilt_x_deg=tilt_x_deg,
        translate_x_mm=0.0,
        translate_y_mm=0.0,
        translate_z_mm=0.0,
        rotate_x_deg=0.0,
        rotate_y_deg=0.0,
        rotate_z_deg=0.0,
        # --- suction cup payload ---
        attach_suction_cup=True,
        suction_cup_radius_mm=suction_radius_mm,
        suction_cup_height_mm=suction_height_mm,
        suction_cup_offset_mm=suction_offset_mm,
        suction_cup_rgba=(0.10, 0.10, 0.10, 1.0),
        suction_cup_lip_rgba=(0.90, 0.20, 0.20, 0.55),
    )
    print(f"      array xml: {array_xml}")

    print("[3/3] Validating XML with MuJoCo ...")
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(array_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    n_bodies = model.nbody
    n_joints = model.njnt
    n_tendons = model.ntendon
    print(f"      bodies={n_bodies}  joints={n_joints}  tendons={n_tendons}")

    return {
        "robot_xml": str(robot_xml),
        "robot_stl": str(robot_xml.parent / "baselink.stl"),
        "array_xml": str(array_xml),
        "robot_length_mm": robot_length,
        "unit_height_mm": unit_height,
        "num_units": num_units,
        "site_points": site_points,
        "count": count,
        "bodies": n_bodies,
        "joints": n_joints,
        "tendons": n_tendons,
        "output_dir": str(output_dir),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=6, help="Number of robots in the array")
    parser.add_argument("--offset-y-mm", type=float, default=80.0, help="Ring radius in mm")
    parser.add_argument("--base-rot-deg", type=float, default=0.0, help="Array rotation offset (deg)")
    parser.add_argument("--tilt-x-deg", type=float, default=-30.0, help="Local tilt of each arm (deg)")
    parser.add_argument("--suction-radius-mm", type=float, default=12.0, help="Suction-cup radius (mm)")
    parser.add_argument("--suction-height-mm", type=float, default=4.0, help="Suction-cup cylinder height (mm)")
    parser.add_argument("--suction-offset-mm", type=float, default=0.0, help="Extra axial offset past tip (mm)")
    parser.add_argument("--output-dir", type=str, default="", help="Output folder (default: extensions/multi-robot-array/output/repro_<ts>)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else None
    info = reproduce(
        output_dir=output_dir,
        count=args.count,
        offset_y_mm=args.offset_y_mm,
        base_rot_deg=args.base_rot_deg,
        tilt_x_deg=args.tilt_x_deg,
        suction_radius_mm=args.suction_radius_mm,
        suction_height_mm=args.suction_height_mm,
        suction_offset_mm=args.suction_offset_mm,
    )
    print("\nDone. Outputs:")
    for key, value in info.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
