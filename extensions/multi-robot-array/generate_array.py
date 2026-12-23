"""Generate a circular array of robots from a single MuJoCo XML."""
from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET


# Number of decimal places used when emitting numeric values in the XML.
_XML_DECIMALS = 9
# MuJoCo converts STL/mesh lengths using the `scale` attribute; the design tool
# builds the STL in millimetres, so the model is in metres when this scale is
# applied. We use this constant everywhere we need to convert mm to m.
_MM_TO_M = 0.001


def _fmt(value: float) -> str:
    """Format a float with the XML emission precision."""
    return f"{float(value):.{_XML_DECIMALS}f}"


def _latest_robot_xml(repo_root: Path) -> Path | None:
    exports = repo_root / "design-tool" / "exports"
    if not exports.exists():
        return None
    candidates = list(exports.glob("xml_*/*robot.xml")) + list(exports.glob("xml_*/*robot_array.xml"))
    if not candidates:
        candidates = list(exports.glob("xml_*/*robot.xml"))
    if not candidates:
        # fallback: any robot.xml under exports
        candidates = list(exports.rglob("robot.xml"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


def _prefix_names(elem: ET.Element, prefix: str) -> None:
    # Prefix name attribute if present
    name = elem.get("name")
    if name:
        elem.set("name", f"{prefix}{name}")

    # Prefix references to sites/geoms/tendons if present
    for attr in ("site", "geom", "tendon", "joint", "body"):
        ref = elem.get(attr)
        if ref:
            elem.set(attr, f"{prefix}{ref}")

    # Recurse
    for child in elem:
        _prefix_names(child, prefix)


def _rotation_quat_z(deg: float) -> str:
    rad = math.radians(deg)
    c = math.cos(rad / 2.0)
    s = math.sin(rad / 2.0)
    return f"{c:.9f} 0 0 {s:.9f}"

def _rotation_quat_x(deg: float) -> str:
    rad = math.radians(deg)
    c = math.cos(rad / 2.0)
    s = math.sin(rad / 2.0)
    return f"{c:.9f} {s:.9f} 0 0"

def _rotation_quat_y(deg: float) -> str:
    rad = math.radians(deg)
    c = math.cos(rad / 2.0)
    s = math.sin(rad / 2.0)
    return f"{c:.9f} 0 {s:.9f} 0"

def _quat_mul(q1: str, q2: str) -> str:
    w1, x1, y1, z1 = (float(v) for v in q1.split())
    w2, x2, y2, z2 = (float(v) for v in q2.split())
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return f"{w:.9f} {x:.9f} {y:.9f} {z:.9f}"

def _rotation_quat_xyz(x_deg: float, y_deg: float, z_deg: float) -> str:
    # Apply X then Y then Z rotations (intrinsic XYZ).
    qx = _rotation_quat_x(x_deg)
    qy = _rotation_quat_y(y_deg)
    qz = _rotation_quat_z(z_deg)
    return _quat_mul(_quat_mul(qz, qy), qx)


def _rotate_xy(x: float, y: float, deg: float) -> tuple[float, float]:
    rad = math.radians(deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return (x * c - y * s, x * s + y * c)


def _find_tip_body(body: ET.Element) -> ET.Element:
    """Return the deepest descendant body in a (single-child) body chain.

    The robot XML produced by ``xml_generator.generate_mujoco_xml`` is a
    linear chain of nested bodies (link1 -> link2 -> ... -> linkN) so the
    "tip" body is just the deepest descendant. If a body has multiple body
    children, the first one is followed (this matches the spiral chain in
    practice).
    """
    children = [c for c in body if c.tag == "body"]
    if not children:
        return body
    return _find_tip_body(children[0])


def _build_suction_cup_body(
    prefix: str,
    offset_z_m: float,
    radius_m: float,
    height_m: float,
    lip_radius_factor: float = 1.12,
    lip_height_factor: float = 0.22,
    cup_rgba: Sequence[float] = (0.10, 0.10, 0.10, 1.0),
    lip_rgba: Sequence[float] = (0.90, 0.20, 0.20, 0.55),
) -> ET.Element:
    """Build a passive suction-cup child body (cylinders + contact site).

    The body is positioned with its OPEN end at ``z = 0`` in its parent's
    frame (so attaching it to the tip of linkN with offset_z_m = 0 makes
    the cup touch the tip). The cup wall extends in the -Z direction
    (i.e. away from the arm) for ``height_m``, with a slightly wider and
    thinner sealing lip below it and a contact site at the very bottom.
    """
    cup = ET.Element("body")
    cup.set("name", f"{prefix}suction_cup")
    cup.set("pos", f"0 0 {_fmt(offset_z_m)}")

    # Wall: cylinder along Z, top at z=0, bottom at z=-height_m.
    # MuJoCo cylinder geom size = (radius, half-height) for type=cylinder.
    half_h = height_m * 0.5
    body_geom = ET.SubElement(cup, "geom")
    body_geom.set("name", f"{prefix}suction_body")
    body_geom.set("type", "cylinder")
    body_geom.set("size", f"{_fmt(radius_m)} {_fmt(half_h)}")
    body_geom.set("pos", f"0 0 {_fmt(-half_h)}")
    body_geom.set("rgba", " ".join(_fmt(c) for c in cup_rgba))

    # Sealing lip: a wider, thinner disc just below the wall.
    lip_r = radius_m * lip_radius_factor
    lip_h = height_m * lip_height_factor
    lip_half_h = lip_h * 0.5
    lip_geom = ET.SubElement(cup, "geom")
    lip_geom.set("name", f"{prefix}suction_lip")
    lip_geom.set("type", "cylinder")
    lip_geom.set("size", f"{_fmt(lip_r)} {_fmt(lip_half_h)}")
    lip_geom.set("pos", f"0 0 {_fmt(-height_m - lip_half_h)}")
    lip_geom.set("rgba", " ".join(_fmt(c) for c in lip_rgba))

    # Contact site at the bottom of the lip (the "sealing plane").
    site = ET.SubElement(cup, "site")
    site.set("name", f"{prefix}suction_contact")
    site.set("pos", f"0 0 {_fmt(-height_m - lip_h)}")
    site.set("size", _fmt(radius_m))

    return cup


def build_array(
    input_xml: Path,
    output_xml: Path,
    offset_y_mm: float,
    count: int,
    base_rot_deg: float,
    tilt_x_deg: float,
    translate_x_mm: float = 0.0,
    translate_y_mm: float = 0.0,
    translate_z_mm: float = 0.0,
    rotate_x_deg: float = 0.0,
    rotate_y_deg: float = 0.0,
    rotate_z_deg: float = 0.0,
    attach_suction_cup: bool = False,
    suction_cup_radius_mm: float = 12.0,
    suction_cup_height_mm: float = 4.0,
    suction_cup_offset_mm: float = 0.0,
    suction_cup_lip_radius_factor: float = 1.12,
    suction_cup_lip_height_factor: float = 0.22,
    suction_cup_rgba: Sequence[float] = (0.10, 0.10, 0.10, 1.0),
    suction_cup_lip_rgba: Sequence[float] = (0.90, 0.20, 0.20, 0.55),
) -> None:
    tree = ET.parse(input_xml)
    root = tree.getroot()

    asset = root.find("asset")
    worldbody = root.find("worldbody")
    tendon = root.find("tendon")
    actuator = root.find("actuator")

    if worldbody is None:
        raise RuntimeError("Input XML missing <worldbody>")

    # Create new XML root
    new_root = copy.deepcopy(root)

    # Reset worldbody to keep only non-body elements (ground, light, etc.)
    new_worldbody = new_root.find("worldbody")
    if new_worldbody is None:
        raise RuntimeError("Output XML missing <worldbody>")

    for child in list(new_worldbody):
        if child.tag == "body":
            new_worldbody.remove(child)

    # Identify top-level body(ies) to duplicate
    base_bodies = [child for child in worldbody if child.tag == "body"]

    # Prepare tendon/actuator containers
    new_tendon = new_root.find("tendon")
    new_actuator = new_root.find("actuator")
    if new_tendon is None and tendon is not None:
        new_tendon = ET.SubElement(new_root, "tendon")
    if new_actuator is None and actuator is not None:
        new_actuator = ET.SubElement(new_root, "actuator")
    if new_tendon is not None:
        for child in list(new_tendon):
            new_tendon.remove(child)
    if new_actuator is not None:
        for child in list(new_actuator):
            new_actuator.remove(child)

    # Normalize mesh file paths and copy meshes next to output
    assets = new_root.find("asset")
    if assets is not None:
        for mesh in assets.findall("mesh"):
            file_attr = mesh.get("file")
            if not file_attr:
                continue
            src = (input_xml.parent / file_attr).resolve()
            dst = (output_xml.parent / Path(file_attr).name).resolve()
            try:
                dst.parent.mkdir(parents=True, exist_ok=True)
                if src.exists():
                    if dst != src:
                        dst.write_bytes(src.read_bytes())
                mesh.set("file", dst.name)
            except Exception:
                # If copy fails, keep original path
                mesh.set("file", file_attr)

    # Base position from first body (if provided)
    base_pos = "0 0 0"
    if base_bodies:
        base_pos = base_bodies[0].get("pos", "0 0 0")
    # Build array
    offset_y_m = offset_y_mm * 0.001
    base_tree = ET.SubElement(new_worldbody, "body")
    base_tree.set("name", "array_base")
    base_tree.set("pos", base_pos)
    # add free joint so array_base is draggable in MuJoCo
    base_tree.append(ET.fromstring('<joint name="array_base_free" type="free"/>'))
    
    base_tree.append(ET.fromstring('<geom name="array_base_marker" type="box" size="0.0025 0.0025 0.0025" rgba="0.2 0.6 0.9 0.5" contype="0" conaffinity="0"/>'))

    for idx in range(count):
        prefix = f"r{idx + 1}_"
        angle = base_rot_deg + idx * (360.0 / count)
        # start at (0, offset_y, 0) in world, then rotate around world Z
        px, py = _rotate_xy(0.0, offset_y_m, angle)

        qz = _rotation_quat_z(angle)
        qx = _rotation_quat_x(tilt_x_deg)

        bx, by, bz = (float(v) for v in base_pos.split())
        wx = px - bx
        wy = py - by
        wz = 0.0 - bz

        wrapper = ET.SubElement(base_tree, "body")
        wrapper.set("name", f"{prefix}base")
        wrapper.set("pos", f"{wx:.9f} {wy:.9f} {wz:.9f}")
        wrapper.set("quat", qz)

        for idx_body, body in enumerate(base_bodies):
            cloned = copy.deepcopy(body)
            if idx_body == 0:
                # apply local X tilt to first link only
                base_quat = cloned.get("quat", "1 0 0 0")
                tilted = _quat_mul(base_quat, _rotation_quat_x(tilt_x_deg))
                cloned.set("quat", tilted)
            _prefix_names(cloned, prefix)
            wrapper.append(cloned)

        # Attach a passive suction cup to the deepest body (the tip) of this
        # robot so every arm in the array gets one. We don't move the cup
        # along Z by default (offset_z_m = 0), so the cup's open end sits at
        # the same z as the linkN origin; the user can add a positive
        # ``suction_cup_offset_mm`` to leave a small gap.
        if attach_suction_cup:
            tip_body = _find_tip_body(wrapper)
            cup = _build_suction_cup_body(
                prefix=prefix,
                offset_z_m=-suction_cup_offset_mm * _MM_TO_M,
                radius_m=suction_cup_radius_mm * _MM_TO_M,
                height_m=suction_cup_height_mm * _MM_TO_M,
                lip_radius_factor=suction_cup_lip_radius_factor,
                lip_height_factor=suction_cup_lip_height_factor,
                cup_rgba=suction_cup_rgba,
                lip_rgba=suction_cup_lip_rgba,
            )
            tip_body.append(cup)

        # Copy tendons/actuators with prefix
        if tendon is not None and new_tendon is not None:
            for t in tendon:
                t_clone = copy.deepcopy(t)
                _prefix_names(t_clone, prefix)
                new_tendon.append(t_clone)
        if actuator is not None and new_actuator is not None:
            for a in actuator:
                a_clone = copy.deepcopy(a)
                _prefix_names(a_clone, prefix)
                new_actuator.append(a_clone)

    tx = translate_x_mm * 0.001
    ty = translate_y_mm * 0.001
    tz = translate_z_mm * 0.001
    if any(abs(v) > 1e-9 for v in (tx, ty, tz, rotate_x_deg, rotate_y_deg, rotate_z_deg)):
        root_quat = _rotation_quat_xyz(rotate_x_deg, rotate_y_deg, rotate_z_deg)
        array_root = ET.Element("body")
        array_root.set("name", "array_root")
        array_root.set("pos", f"{tx:.9f} {ty:.9f} {tz:.9f}")
        array_root.set("quat", root_quat)
        if new_worldbody is not None:
            new_worldbody.remove(base_tree)
            array_root.append(base_tree)
            new_worldbody.append(array_root)

    output_xml.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(new_root).write(output_xml, encoding="utf-8", xml_declaration=True)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    default_input = _latest_robot_xml(repo_root)

    parser = argparse.ArgumentParser(description="Generate a circular robot array XML")
    parser.add_argument("--input", type=str, default=str(default_input) if default_input else "",
                        help="Input robot.xml (default: latest export)")
    parser.add_argument("--output", type=str, default="extensions/multi-robot-array/output/robot_array.xml",
                        help="Output robot_array.xml")
    parser.add_argument("--offset-y-mm", type=float, default=80, help="World Y translation (mm)")
    parser.add_argument("--count", type=int, default=6, help="Number of robots in array")
    parser.add_argument("--base-rot-deg", type=float, default=0.0,
                        help="Array rotation offset around Z (deg)")
    parser.add_argument("--tilt-x-deg", type=float, default=-30,
                        help="Local X-axis tilt after placement (deg)")
    parser.add_argument("--translate-x-mm", type=float, default=0.0, help="Global X translation (mm)")
    parser.add_argument("--translate-y-mm", type=float, default=0.0, help="Global Y translation (mm)")
    parser.add_argument("--translate-z-mm", type=float, default=0.0, help="Global Z translation (mm)")
    parser.add_argument("--rotate-x-deg", type=float, default=0.0, help="Global X rotation (deg)")
    parser.add_argument("--rotate-y-deg", type=float, default=0.0, help="Global Y rotation (deg)")
    parser.add_argument("--rotate-z-deg", type=float, default=0.0, help="Global Z rotation (deg)")
    parser.add_argument("--attach-suction-cup", action="store_true",
                        help="Attach a passive suction cup to the tip of every robot in the array.")
    parser.add_argument("--suction-cup-radius-mm", type=float, default=12.0,
                        help="Suction-cup wall radius (mm).")
    parser.add_argument("--suction-cup-height-mm", type=float, default=4.0,
                        help="Suction-cup wall height (mm).")
    parser.add_argument("--suction-cup-offset-mm", type=float, default=0.0,
                        help="Extra gap (mm) between the robot tip and the cup's open end. "
                             "Positive values push the cup further away from the tip.")
    parser.add_argument("--suction-cup-lip-radius-factor", type=float, default=1.12,
                        help="Lip radius as a multiple of the wall radius (e.g. 1.12 = 12 percent wider).")
    parser.add_argument("--suction-cup-lip-height-factor", type=float, default=0.22,
                        help="Lip height as a fraction of the wall height.")

    args = parser.parse_args()
    if not args.input:
        raise SystemExit("No input XML found. Use --input to specify robot.xml")

    build_array(
        Path(args.input),
        Path(args.output),
        args.offset_y_mm,
        args.count,
        args.base_rot_deg,
        args.tilt_x_deg,
        args.translate_x_mm,
        args.translate_y_mm,
        args.translate_z_mm,
        args.rotate_x_deg,
        args.rotate_y_deg,
        args.rotate_z_deg,
        attach_suction_cup=args.attach_suction_cup,
        suction_cup_radius_mm=args.suction_cup_radius_mm,
        suction_cup_height_mm=args.suction_cup_height_mm,
        suction_cup_offset_mm=args.suction_cup_offset_mm,
        suction_cup_lip_radius_factor=args.suction_cup_lip_radius_factor,
        suction_cup_lip_height_factor=args.suction_cup_lip_height_factor,
    )
    print(f"Wrote: {args.output}")


if __name__ == "__main__":
    main()
