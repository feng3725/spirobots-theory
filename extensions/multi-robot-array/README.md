# Multi-Robot Array Extension

This extension duplicates a single spiral robot (any `robot.xml` produced
by the design tool) into a circular array and optionally attaches a
**passive suction cup** to the tip of every arm.

## Requirements

- Python environment with:
  - `mujoco`
  - `PySide6`
  - `cadquery` (only required if you regenerate the robot STL+XML via
    `reproduce_array.py`)
  - `imageio` (only required if you want to render PNG snapshots)

If you use the repository's `design-tool/.venv`, run:

```powershell
.\design-tool\.venv\Scripts\python -m pip install -r design-tool\requirements.txt
.\design-tool\.venv\Scripts\python -m pip install imageio
```

## Quick start: one-shot reproduction

`reproduce_array.py` builds the canonical 6-arm array from the
design-tool's default parameters, attaches a suction cup to every tip,
and validates the resulting XML with MuJoCo. Render a snapshot too:

```powershell
.\design-tool\.venv\Scripts\python -m extensions.multi-robot-array.reproduce_array
.\design-tool\.venv\Scripts\python extensions\multi-robot-array\render_screenshot.py `
    --xml extensions\multi-robot-array\output\<latest>\robot_array.xml `
    --png extensions\multi-robot-array\output\<latest>\robot_array.png `
    --width 600 --height 450
```

## Run the GUI

```powershell
.\design-tool\.venv\Scripts\python extensions\multi-robot-array\array_gui.py
```

1. Select an input MuJoCo XML (`robot.xml`).
2. Adjust array parameters:
   - `offset_y_mm` (default 80)
   - `count` (default 6)
   - `base_rot_deg` (default 0)
   - `tilt_x_deg` (default -30)
3. Toggle **Suction Cup** parameters:
   - `Attach suction cup` (default off)
   - `Radius (mm)` (default 12)
   - `Height (mm)` (default 4)
   - `Offset (mm)` (default 0)
   - `Lip radius x` (default 1.12)
   - `Lip height x` (default 0.22)
4. Click:
   - `Open MuJoCo Viewer (Input)` to inspect the input XML.
   - `Open MuJoCo Viewer (Array)` to generate the array XML and open it.
   - `Export XML` to write the final array XML to disk.

## CLI Generator

You can also generate arrays directly with:

```powershell
.\design-tool\.venv\Scripts\python extensions\multi-robot-array\generate_array.py `
    --input design-tool\exports\xml_<ts>\robot.xml `
    --output extensions\multi-robot-array\output\robot_array.xml `
    --count 6 --offset-y-mm 80 --tilt-x-deg -30 `
    --attach-suction-cup `
    --suction-cup-radius-mm 12 --suction-cup-height-mm 4
```

Run `python generate_array.py --help` for the full list of options.

## Suction cup geometry

The cup is a passive rigid payload built from three MuJoCo native
geometries attached as a child body of the deepest (tip) link of each
robot:

| Element        | Type     | Description                                    |
|----------------|----------|------------------------------------------------|
| `*_suction_body` | cylinder | The cup wall, dark gray                        |
| `*_suction_lip`  | cylinder | A wider, thinner sealing disc, semi-transparent red |
| `*_suction_contact` | site  | A sphere-sized contact marker at the sealing plane |

`*` is the per-robot prefix (`r1_`, `r2_`, …) so all names are unique
even when many robots coexist in one world. No actuator is attached;
the cup is a passive rigid body, so the user can drive the arm with the
cable tendons and have the cup press against a target surface.

## Output

By default the array XML and a per-iteration preview are written to:

```
extensions/multi-robot-array/output/robot_array.xml
extensions/multi-robot-array/output/_preview_robot_array.xml
```

The `reproduce_array.py` script writes everything under
`output/repro_<timestamp>/`, including the source `robot.xml`,
`baselink.stl`, the final `robot_array.xml`, and a rendered
`robot_array.png`.

