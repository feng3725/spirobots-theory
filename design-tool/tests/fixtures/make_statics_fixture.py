"""Turn a design-tool MuJoCo export into a mesh-free statics fixture.

    python tests/fixtures/make_statics_fixture.py <exported robot.xml> <out.xml>

What changes, and why it does not change the statics:

  * each link gets an explicit <inertial> with the mass, centre of mass
    and inertia MuJoCo computed from its mesh, so the dynamics are those
    of the export;
  * the STL is written into the file as inline vertices (MuJoCo uses
    their convex hull, which is the unit itself: the export's unit is a
    convex hexagonal prism), so no STL is needed.  The link geoms keep
    their shape but get contype = conaffinity = 0: they collide with
    nothing unless a test turns them on (check_arm_grasp_mujoco.py);
  * the ground, light, textures and materials are dropped;
  * tendon frictionloss is set to 0, because the static model being
    checked has frictionless holes;
  * the tendon motors get gear = -1 and ctrlrange 0..1000, so ctrl is the
    cable tension in newtons and a positive value pulls.  (The export's
    own gear is +1 times the spin box value, which pushes the cable.)

Joints, ranges, stiffness, damping, link offsets and every tendon site
are copied unchanged.
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def _stl_vertices(path: Path):
    """Unique vertices of a binary STL (mm, as the design tool writes it)."""
    import struct

    import numpy as np

    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    pts = []
    for i in range(n):
        vals = struct.unpack("<12f", data[84 + 50 * i: 84 + 50 * i + 48])
        pts += [vals[3:6], vals[6:9], vals[9:12]]
    return np.unique(np.round(np.array(pts, dtype=float), 6), axis=0)


def convert(src: Path, dst: Path, note: str = "") -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(src))
    tree = ET.parse(src)
    root = tree.getroot()

    # Inline the mesh vertices; drop textures and materials.
    asset = root.find("asset")
    new_asset = ET.Element("asset")
    if asset is not None:
        for mesh in asset.findall("mesh"):
            verts = _stl_vertices(src.parent / mesh.get("file"))
            el = ET.SubElement(new_asset, "mesh", name=mesh.get("name"))
            el.set("vertex", " ".join(f"{v:.9g}" for v in verts.reshape(-1)))
            if mesh.get("scale"):
                el.set("scale", mesh.get("scale"))
        root.remove(asset)
        root.insert(list(root).index(root.find("worldbody")), new_asset)
    world = root.find("worldbody")
    for el in list(world):
        if el.tag in ("geom", "light"):
            world.remove(el)

    for body in root.iter("body"):
        name = body.get("name")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for geom in body.findall("geom"):
            geom.set("contype", "0")
            geom.set("conaffinity", "0")
            for key in ("material", "rgba"):
                geom.attrib.pop(key, None)
        inertial = ET.Element("inertial")
        inertial.set("pos", " ".join(f"{v:.9g}" for v in model.body_ipos[bid]))
        inertial.set("quat", " ".join(f"{v:.9g}" for v in model.body_iquat[bid]))
        inertial.set("mass", f"{model.body_mass[bid]:.9g}")
        inertial.set("diaginertia", " ".join(f"{v:.9g}" for v in model.body_inertia[bid]))
        # <inertial> must come before child bodies; put it first.
        body.insert(0, inertial)

    for spatial in root.iter("spatial"):
        spatial.set("frictionloss", "0")

    act = root.find("actuator")
    if act is not None:
        for motor in act.findall("motor"):
            motor.set("gear", "-1")
            motor.set("ctrlrange", "0 1000")
            motor.set("ctrllimited", "true")

    ET.indent(tree, space="  ")
    body = ET.tostring(root, encoding="unicode")
    header = (
        "<!--\n"
        "  Statics fixture: design-tool MuJoCo export with explicit inertials,\n"
        "  inline unit meshes that collide with nothing (contype = conaffinity = 0),\n"
        "  frictionless tendons and pulling motors (ctrl = tension in N).\n"
        "  Made by tests/fixtures/make_statics_fixture.py.\n"
        + (f"  {note}\n" if note else "")
        + "-->\n"
    )
    dst.write_text(header + body + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]), " ".join(sys.argv[3:]))
