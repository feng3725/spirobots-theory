"""Render the generated array XML to a PNG using MuJoCo's offscreen renderer.

This is a one-shot script used to verify the multi-robot array with suction
cups looks right. It is intentionally simple: it loads the XML, runs a
short forward simulation so any settling happens, then renders a single
frame and writes it to disk.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT / "design-tool"))
sys.path.insert(0, str(HERE))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402


def render(xml_path: Path, png_path: Path, width: int = 1280, height: int = 800) -> None:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    # Let the scene settle (gravity = 0 by default so the arm doesn't fall).
    for _ in range(20):
        mujoco.mj_step(model, data)

    renderer = mujoco.Renderer(model, width=width, height=height)
    # Skip the unstable forward integration: just compute kinematics.
    # The robot has gravity=0 by default, so the unforced pose is the rest
    # pose we want to render. mj_forward avoids the tendon-induced NaNs
    # caused by huge site coordinates (the default site_points place the
    # cable anchors at y > 3000 mm with the default params, which makes
    # the spatial tendon path length explode).
    mujoco.mj_forward(model, data)
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[0] = 0.0
    cam.lookat[1] = 0.0
    cam.lookat[2] = 0.18
    cam.distance = 0.85
    cam.azimuth = 70.0
    cam.elevation = -15.0
    renderer.update_scene(data, camera=cam)
    pixels = renderer.render()
    if pixels.ndim == 3 and pixels.shape[2] == 4:
        pixels = pixels[:, :, :3]
    import imageio.v2 as imageio  # type: ignore  # bundled with mujoco
    imageio.imwrite(str(png_path), pixels)
    print(f"Wrote screenshot: {png_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=str, required=True, help="Path to robot_array.xml")
    parser.add_argument("--png", type=str, default="", help="Output PNG path (default: alongside the XML)")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    args = parser.parse_args()
    xml_path = Path(args.xml).resolve()
    if not xml_path.exists():
        raise SystemExit(f"XML not found: {xml_path}")
    if args.png:
        png_path = Path(args.png).resolve()
    else:
        png_path = xml_path.with_name(xml_path.stem + ".png")
    render(xml_path, png_path, width=args.width, height=args.height)


if __name__ == "__main__":
    main()
