"""Turn a design-tool MuJoCo export into a mesh-free statics fixture.

    python tests/fixtures/make_statics_fixture.py <exported robot.xml> <out.xml>

What changes, and why it does not change the statics:

  * each link's mesh geom is replaced by an <inertial> with the mass,
    centre of mass and inertia MuJoCo computed from that mesh, so the
    dynamics are those of the export and no STL is needed;
  * the ground, light, textures and materials are dropped (no contacts
    are left, which is what a free-curl test needs);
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


def convert(src: Path, dst: Path, note: str = "") -> None:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(src))
    tree = ET.parse(src)
    root = tree.getroot()

    for tag in ("asset",):
        for el in root.findall(tag):
            root.remove(el)
    world = root.find("worldbody")
    for el in list(world):
        if el.tag in ("geom", "light"):
            world.remove(el)

    for body in root.iter("body"):
        name = body.get("name")
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for geom in body.findall("geom"):
            body.remove(geom)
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
        "  Statics fixture: design-tool MuJoCo export with meshes replaced by\n"
        "  their inertials, no contacts, frictionless tendons and pulling motors\n"
        "  (ctrl = tension in N).  Made by tests/fixtures/make_statics_fixture.py.\n"
        + (f"  {note}\n" if note else "")
        + "-->\n"
    )
    dst.write_text(header + body + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]), " ".join(sys.argv[3:]))
