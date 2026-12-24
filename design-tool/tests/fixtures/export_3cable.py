"""Export the design tool's default arm with 3 cables and ball joints.

    python tests/fixtures/export_3cable.py <Open-Spiral-Robots/design-tool> \
        <robot_info.json> <baselink.stl> <out.xml>

`robot_info.json` and `baselink.stl` come from a 2-cable build of the same
design (spirob-suckers: `python build_robot.py --out build/fixture_default`):
the unit height, scale, length and hole positions (site points) do not depend
on the number of cables.  This script then calls the design tool's own
`xml_generator.generate_mujoco_xml` with what the GUI passes for a 3-cable
arm (`joint_type="ball"`, joint limit = dtheta, `cable_mode=3`).

The unit mesh is the 2-cable unit (the 3-cable unit of the CAD tool has
other flats cut into it).  The mesh only sets the masses, and the statics
checked with this fixture do not depend on them.  The output still has the
export's actuator sign (positive ctrl pushes); `make_statics_fixture.py`
fixes that.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    tool, info_path, stl, out = (Path(a) for a in sys.argv[1:])
    sys.path.insert(0, str(tool.resolve()))
    from xml_generator import generate_mujoco_xml

    info = json.loads(info_path.read_text())
    design = info["design"]
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(stl, out.parent / "baselink.stl")
    generate_mujoco_xml(
        out,
        stl_name="baselink.stl",
        unit_height=info["unit_height"],
        scale=info["scale"],
        num_units=info["num_units"],
        joint_type="ball",
        joint_limit_deg=design["dtheta_deg"],
        robot_length=info["robot_length"],
        site_points=tuple(info["site_points"]),
        cable_mode=3,
        joint_stiffness=design["joint_stiffness"],
        joint_damping=design["joint_damping"],
        gravity=0.0,
        tendon_configs=[{"gear": design["tendon_gear"], "ctrl_lo": -1.0, "ctrl_hi": 1.0}] * 3,
    )


if __name__ == "__main__":
    main()
