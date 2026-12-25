"""Master runner: execute all test scripts and summarize."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

TEST_SCRIPTS = [
    "test_innovations.py",
    "test_controller.py",
    "test_variable_mujoco.py",
    "test_innovations_panel.py",
    "test_innovations_v2.py",
    "test_theory_v3.py",
    "test_tendon_statics.py",
    "test_tendon_statics_3d.py",
    "test_arm_grasp.py",
    "test_arm_friction.py",
    "integration_closed_loop.py",
    "reproduce_paper.py",
]


def main() -> int:
    total = 0
    passed = 0
    failed = 0
    for script in TEST_SCRIPTS:
        path = HERE / script
        if not path.exists():
            print(f"SKIP {script}: not found")
            continue
        total += 1
        print(f"\n=== Running {script} ===")
        result = subprocess.run(
            [sys.executable, str(path)],
            cwd=str(HERE.parent),
            capture_output=True,
            text=True,
        )
        # Get last few lines (the result summary)
        lines = result.stdout.splitlines()
        for line in lines[-8:]:
            print(line)
        if result.returncode == 0:
            passed += 1
            print(f"PASS {script}")
        else:
            failed += 1
            print(f"FAIL {script}")
            if result.stderr:
                print(result.stderr[-1000:])
    print()
    print("=" * 60)
    print(f"Master test summary: {passed}/{total} test scripts passed, {failed} failed")
    print("=" * 60)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())