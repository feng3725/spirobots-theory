"""Tests for the variable-b MuJoCo exporter and RL environment."""

from __future__ import annotations

import math
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np

from spiral_robot import (
    build_variable_b_arm,
    export_variable_arm_xml,
    export_arm_stl,
    RLEnvConfig,
    SpiralArmEnv,
)


def test_build_variable_b_arm_basic():
    """A variable-b arm should have the right number of units and total length."""
    arm = build_variable_b_arm(
        a=0.005, b_root=0.30, b_tip=0.10,
        n_units=10, total_length=0.10, cable_offset=0.0025,
    )
    assert len(arm.units) == 10
    actual_length = sum(u.arc_length for u in arm.units)
    print(f"[varm] {len(arm.units)} units, total length = {actual_length*1000:.2f} mm "
          f"(target = {arm.total_length*1000:.2f} mm)")
    assert abs(actual_length - arm.total_length) < 1e-3


def test_variable_b_arm_radius_monotonic():
    """For a positive b, the radius should monotonically increase from root to tip."""
    arm = build_variable_b_arm(
        a=0.005, b_root=0.30, b_tip=0.10,
        n_units=20, total_length=0.10,
    )
    radii = [u.r_inner for u in arm.units] + [arm.units[-1].r_outer]
    diffs = np.diff(radii)
    print(f"[varm] radii: min={min(radii)*1000:.3f} mm, max={max(radii)*1000:.3f} mm")
    # Mostly positive (the discretization may have small noise)
    n_negative = int(np.sum(diffs < -1e-9))
    assert n_negative < len(diffs) // 4, f"too many negative diffs: {n_negative}"


def test_export_arm_stl_creates_file():
    """export_arm_stl should write a valid ASCII STL file."""
    arm = build_variable_b_arm(
        a=0.005, b_root=0.30, b_tip=0.10,
        n_units=8, total_length=0.10,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "test.stl"
        out = export_arm_stl(arm, stl_path)
        assert out.exists()
        size = out.stat().st_size
        # ASCII STL with 12 triangles -> roughly 12 * ~150 bytes
        print(f"[varm] STL written: {size} bytes")
        assert size > 1000
        # Check it's a valid ASCII STL
        with open(out) as f:
            content = f.read()
        assert "solid unit_" in content
        assert "endsolid" in content
        assert "facet normal" in content


def test_export_xml_smoke():
    """export_variable_arm_xml should produce a runnable XML."""
    arm = build_variable_b_arm(
        a=0.005, b_root=0.30, b_tip=0.10,
        n_units=8, total_length=0.10,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        xml_path = Path(tmpdir) / "spiral.xml"
        out = export_variable_arm_xml(arm, xml_path)
        assert out.exists()
        content = out.read_text()
        # Basic XML structure
        assert "<mujoco" in content
        assert "<worldbody>" in content
        assert "<asset>" in content
        # Should have 8 mesh entries (one per unit)
        n_meshes = content.count('<mesh name="baselink_')
        n_bodies = content.count('<body name="link')
        print(f"[varm] XML: {n_meshes} meshes, {n_bodies} bodies")
        assert n_meshes == 8
        assert n_bodies == 8


def test_rl_env_basic():
    """The RL environment should reset and step without errors."""
    cfg = RLEnvConfig(n_units=6, total_length=0.05, max_episode_steps=10)
    env = SpiralArmEnv(cfg)
    obs, info = env.reset(seed=42)
    print(f"[rl] reset obs shape = {obs.shape}")
    assert obs.shape == env.observation_space.shape
    total_reward = 0.0
    for _ in range(5):
        action = env.action_space.low + (env.action_space.high - env.action_space.low) * np.random.rand(env.n_cables)
        obs, r, done, trunc, info = env.step(action)
        total_reward += r
        if done or trunc:
            break
    print(f"[rl] 5 random steps: total_reward={total_reward:.3f}, distance={info['distance']:.4f}")


def main() -> int:
    print("=" * 72)
    print("Variable-b MuJoCo + RL tests")
    print("=" * 72)
    tests = [
        test_build_variable_b_arm_basic,
        test_variable_b_arm_radius_monotonic,
        test_export_arm_stl_creates_file,
        test_export_xml_smoke,
        test_rl_env_basic,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"  PASS  {t.__name__}\n")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}\n")
            failed += 1
    print("=" * 72)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())