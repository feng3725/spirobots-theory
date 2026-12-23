"""Render the modal spectrum comparison report."""
import sys

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot import (  # noqa: E402
    format_spectrum_comparison,
    modal_spectrum_comparison,
)

res = modal_spectrum_comparison(
    length=1.0, n_nodes=40,
    b_values=(0.01, 0.03, 0.06, 0.10),
    a=0.05, n_turns=2.0, mu=0.05, EA=2.0, EI=2.0e-4, tension=0.5,
    n_modes=12, n_convergence=(20, 40, 80, 160),
)
print(format_spectrum_comparison(res))
