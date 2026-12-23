"""
Generalized spiral families and the performance landscape between them.

Innovation #2: the paper's curve is the logarithmic spiral
`r = a*exp(b*theta)`.  This module asks the natural follow-up question:
is the log spiral the *right* family, or does another classical spiral
dominate it under the constraints that actually matter for a
cable-driven spiral arm?

Families implemented.  All are written in the common form

    r(theta) = a * f(theta; shape)

so that a single scale factor `a` controls the size and every family can
be normalized to a common total arc length, which is what makes the
comparison fair:

    logarithmic   r = a*exp(b*theta)        shape: b
    archimedean   r = a*(1 + c*theta)        shape: c
    fermat        r = a*sqrt(theta)          shape: -
    lituus        r = a/theta                shape: -
    algebraic     r = a*theta**k             shape: k

Because the families share the `r = a*f(theta)` form, they feed
directly into the generalized-spiral machinery that already exists:
the local pitch of a family is `b_eff(theta) = f'(theta)/f(theta)`, and
`sample_generalized_spiral` reproduces each family from that pitch
profile.  This module therefore cross-validates two independent code
paths -- the closed-form family geometry below, and the generic
`b(theta)` integrator in `variable_spiral.py`.

Geometry used:

    arc length      ds/dtheta = a * sqrt(f^2 + f'^2)
    curvature       kappa = (f^2 + 2f'^2 - f*f'') / (a * (f^2 + f'^2)^1.5)
    tangent angle   psi = arctan(f / f')

The curvature is the standard polar curvature of a curve given by
`r(theta)`.  For the logarithmic spiral it reduces to the paper's
`1/(r*sqrt(1+b^2))`, which is what makes the comparison trustworthy.

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Gray, Modern Differential Geometry of Curves and Surfaces
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .workspace import _region_integrals


# ---------------------------------------------------------------------------
# Family definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpiralFamily:
    """A spiral family in the common form `r(theta) = a * f(theta; shape)`.

    Attributes:
        name: family name, e.g. "logarithmic".
        shape_param: the dimensionless shape parameter of the family.
        f: radius shape function f(theta).
        df: first derivative f'(theta).
        ddf: second derivative f''(theta).
        theta_min: smallest admissible theta (exclusive for families
            with a singularity at the origin).
        shape_label: human-readable name of the shape parameter.
        description: one-line description.
    """

    name: str
    shape_param: float
    f: Callable[[float], float]
    df: Callable[[float], float]
    ddf: Callable[[float], float]
    theta_min: float
    shape_label: str
    description: str

    def r(self, theta: float, a: float) -> float:
        return a * self.f(theta)


def _logarithmic(b: float) -> SpiralFamily:
    return SpiralFamily(
        name="logarithmic",
        shape_param=float(b),
        f=lambda t: math.exp(b * t),
        df=lambda t: b * math.exp(b * t),
        ddf=lambda t: b * b * math.exp(b * t),
        theta_min=-math.inf,
        shape_label="b",
        description="r = a*exp(b*theta); the log spiral used by the paper.",
    )


def _archimedean(c: float) -> SpiralFamily:
    """r = a*(1 + c*theta), i.e. the classical Archimedean spiral.

    `c` is the dimensionless ratio b/a, so `r = a + (a*c)*theta` and the
    family keeps the common `r = a*f` form.
    """
    return SpiralFamily(
        name="archimedean",
        shape_param=float(c),
        f=lambda t: 1.0 + c * t,
        df=lambda t: c,
        ddf=lambda t: 0.0,
        theta_min=(-1.0 / c) if c > 0 else -math.inf,
        shape_label="c",
        description="r = a*(1 + c*theta); constant radial pitch.",
    )


def _fermat(_shape: float = 0.0) -> SpiralFamily:
    """r = a*sqrt(theta), i.e. r^2 = a^2*theta."""
    return SpiralFamily(
        name="fermat",
        shape_param=0.0,
        f=lambda t: math.sqrt(t),
        df=lambda t: 0.5 / math.sqrt(t),
        ddf=lambda t: -0.25 / (t ** 1.5),
        theta_min=0.0,
        shape_label="-",
        description="r = a*sqrt(theta); r^2 = a^2*theta.",
    )


def _lituus(_shape: float = 0.0) -> SpiralFamily:
    """r = a/theta, i.e. the hyperbolic or lituus spiral."""
    return SpiralFamily(
        name="lituus",
        shape_param=0.0,
        f=lambda t: 1.0 / t,
        df=lambda t: -1.0 / (t * t),
        ddf=lambda t: 2.0 / (t ** 3),
        theta_min=0.0,
        shape_label="-",
        description="r = a/theta; hyperbolic spiral, tightest at the tip.",
    )


def _algebraic(k: float) -> SpiralFamily:
    """r = a*theta**k."""
    return SpiralFamily(
        name="algebraic",
        shape_param=float(k),
        f=lambda t: t ** k,
        df=lambda t: k * (t ** (k - 1.0)),
        ddf=lambda t: k * (k - 1.0) * (t ** (k - 2.0)),
        theta_min=0.0,
        shape_label="k",
        description="r = a*theta**k; algebraic spiral.",
    )


_BUILDERS: Dict[str, Callable[[float], SpiralFamily]] = {
    "logarithmic": _logarithmic,
    "archimedean": _archimedean,
    "fermat": _fermat,
    "lituus": _lituus,
    "algebraic": _algebraic,
}


def family_by_name(name: str, shape_param: float = 0.0) -> SpiralFamily:
    """Look up a spiral family by name.

    Args:
        name: one of "logarithmic", "archimedean", "fermat", "lituus",
            "algebraic".
        shape_param: the family's shape parameter.  Ignored for the
            families that have none ("fermat", "lituus").

    Returns:
        The SpiralFamily.
    """
    key = name.strip().lower()
    if key not in _BUILDERS:
        raise ValueError(
            f"unknown spiral family {name!r}; "
            f"expected one of {sorted(_BUILDERS)}."
        )
    return _BUILDERS[key](shape_param)


def family_catalog() -> List[dict]:
    """Describe every available family."""
    return [
        {
            "name": "logarithmic",
            "shape_param": "b",
            "description": _logarithmic(1.0).description,
        },
        {
            "name": "archimedean",
            "shape_param": "c",
            "description": _archimedean(1.0).description,
        },
        {
            "name": "fermat",
            "shape_param": "-",
            "description": _fermat().description,
        },
        {
            "name": "lituus",
            "shape_param": "-",
            "description": _lituus().description,
        },
        {
            "name": "algebraic",
            "shape_param": "k",
            "description": _algebraic(1.0).description,
        },
    ]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilySamples:
    """Sampled geometry of a spiral family.

    All arrays have the same length and correspond pointwise.
    """

    family: str
    shape_param: float
    a: float
    theta: np.ndarray
    s: np.ndarray
    r: np.ndarray
    x: np.ndarray
    y: np.ndarray
    kappa: np.ndarray
    psi: np.ndarray
    total_length: float

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "shape_param": self.shape_param,
            "a": self.a,
            "theta": self.theta,
            "s": self.s,
            "r": self.r,
            "x": self.x,
            "y": self.y,
            "kappa": self.kappa,
            "psi": self.psi,
            "total_length": self.total_length,
        }


def _check_domain(family: SpiralFamily, theta_start: float, theta_end: float) -> None:
    if theta_end <= theta_start:
        raise ValueError("theta_end must be > theta_start.")
    lo = family.theta_min
    if theta_start <= lo:
        raise ValueError(
            f"family {family.name!r} requires theta > {lo}; "
            f"got theta_start={theta_start}."
        )


def _shape_arrays(family: SpiralFamily, theta: np.ndarray):
    f = np.array([family.f(float(t)) for t in theta], dtype=float)
    df = np.array([family.df(float(t)) for t in theta], dtype=float)
    ddf = np.array([family.ddf(float(t)) for t in theta], dtype=float)
    return f, df, ddf


def _arc_constant(family: SpiralFamily, theta: np.ndarray) -> float:
    """Integral of sqrt(f^2 + f'^2) over the grid (the scale-free length)."""
    f, df, _ = _shape_arrays(family, theta)
    c = np.hypot(f, df)
    return float(np.sum(0.5 * (c[1:] + c[:-1]) * np.diff(theta)))


def _cumulative_arc(
    family: SpiralFamily,
    theta: np.ndarray,
) -> np.ndarray:
    """Cumulative arc length of the family along the grid.

    Uses composite Simpson integration where available, because the
    integrand `sqrt(f^2 + f'^2)` is steep near the origin for the
    families with a singularity there (lituus, fermat): the trapezoidal
    rule loses several digits on those.

    The grid must be uniformly spaced and have an odd number of points
    for Simpson to apply exactly; otherwise the result degrades
    gracefully to the trapezoidal rule.
    """
    f, df, _ = _shape_arrays(family, theta)
    c = np.hypot(f, df)
    try:
        from scipy.integrate import cumulative_simpson

        return cumulative_simpson(c, x=theta, initial=0.0)
    except (ImportError, ValueError):
        return np.concatenate(
            [[0.0], np.cumsum(0.5 * (c[1:] + c[:-1]) * np.diff(theta))]
        )


def arc_length_constant(
    family: SpiralFamily,
    theta_start: float,
    theta_end: float,
) -> float:
    """The scale-free arc length of the family over a theta range.

    The arc length of `r = a*f(theta)` is `a * C`, where `C` depends
    only on the shape.  This returns `C`, computed by adaptive
    quadrature.  It is the reference against which the trapezoidal
    integration used for sampling is verified.
    """
    _check_domain(family, theta_start, theta_end)
    from scipy.integrate import quad

    val, _err = quad(
        lambda t: math.hypot(family.f(t), family.df(t)),
        theta_start,
        theta_end,
        limit=400,
    )
    return float(val)


def normalize_scale(
    family: SpiralFamily,
    theta_start: float,
    theta_end: float,
    total_length: float,
    n_samples: int = 401,
) -> float:
    """Scale factor `a` that gives the family a prescribed arc length.

    The scale-free length is integrated on the same grid that
    `sample_family` uses, so the sampled arc length matches
    `total_length` exactly (up to the trapezoidal rule).

    Args:
        family: the family.
        theta_start, theta_end: angular range.
        total_length: desired arc length (m).
        n_samples: grid resolution.

    Returns:
        The scale factor `a`.
    """
    if total_length <= 0:
        raise ValueError("total_length must be > 0.")
    _check_domain(family, theta_start, theta_end)
    theta = np.linspace(theta_start, theta_end, n_samples)
    c = _cumulative_arc(family, theta)
    return float(total_length / c[-1])


def sample_family(
    family: SpiralFamily,
    a: float,
    theta_start: float,
    theta_end: float,
    n_samples: int = 401,
) -> FamilySamples:
    """Sample a spiral family with a given scale factor.

    Args:
        family: the family.
        a: scale factor, `r = a*f(theta)`.
        theta_start, theta_end: angular range.
        n_samples: number of samples.

    Returns:
        FamilySamples.
    """
    if a <= 0:
        raise ValueError("a must be > 0.")
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2.")
    _check_domain(family, theta_start, theta_end)

    theta = np.linspace(theta_start, theta_end, n_samples)
    f, df, ddf = _shape_arrays(family, theta)

    s = a * _cumulative_arc(family, theta)

    r = a * f
    denom = (f * f + df * df) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(denom > 0.0, (f * f + 2.0 * df * df - f * ddf) / (a * denom), 0.0)
    psi = np.arctan2(f, df)

    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return FamilySamples(
        family=family.name,
        shape_param=family.shape_param,
        a=float(a),
        theta=theta,
        s=s,
        r=r,
        x=x,
        y=y,
        kappa=kappa,
        psi=psi,
        total_length=float(s[-1]),
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FamilyMetrics:
    """Performance metrics of one spiral family at a fixed arc length.

    Every metric is computed at a *common* total arc length, which is
    the only way the comparison is meaningful: a bigger curve is
    trivially better at everything.
    """

    family: str
    shape_param: float
    a: float
    total_length: float
    theta_start: float
    theta_end: float
    r_min: float
    r_max: float
    radial_growth: float
    area_enclosed: float
    fill_ratio: float
    kappa_min: float
    kappa_max: float
    kappa_mean: float
    min_bend_radius: float
    turns: float

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "shape_param": self.shape_param,
            "a": self.a,
            "total_length": self.total_length,
            "theta_start": self.theta_start,
            "theta_end": self.theta_end,
            "r_min": self.r_min,
            "r_max": self.r_max,
            "radial_growth": self.radial_growth,
            "area_enclosed": self.area_enclosed,
            "fill_ratio": self.fill_ratio,
            "kappa_min": self.kappa_min,
            "kappa_max": self.kappa_max,
            "kappa_mean": self.kappa_mean,
            "min_bend_radius": self.min_bend_radius,
            "turns": self.turns,
        }


def _enclosed_area(samples: FamilySamples) -> float:
    """Area of the region bounded by the spiral and its mirror image.

    Reuses the exact region-integral machinery from `workspace.py`, so
    the area is the geometrically enclosed region even when the spiral
    crosses the base axis and the closed curve self-intersects.
    """
    pts = np.stack([samples.x, samples.y], axis=1)
    mirrored = pts.copy()
    mirrored[:, 1] *= -1.0
    closed = np.vstack([pts, mirrored[::-1]])
    area, _moment, _mx, _my = _region_integrals(closed)
    return float(area)


def family_metrics(
    family: SpiralFamily,
    theta_start: float,
    theta_end: float,
    total_length: float,
    n_samples: int = 401,
) -> FamilyMetrics:
    """Metrics of one spiral family normalized to a given arc length.

    Args:
        family: the family.
        theta_start, theta_end: angular range.
        total_length: arc length to normalize to (m).
        n_samples: grid resolution.

    Returns:
        FamilyMetrics.
    """
    a = normalize_scale(family, theta_start, theta_end, total_length, n_samples)
    s = sample_family(family, a, theta_start, theta_end, n_samples)

    area = _enclosed_area(s)
    r_max = float(s.r.max())
    r_min = float(s.r.min())
    fill = area / (math.pi * r_max * r_max) if r_max > 0 else 0.0

    kmax = float(s.kappa.max())
    return FamilyMetrics(
        family=family.name,
        shape_param=family.shape_param,
        a=a,
        total_length=float(s.total_length),
        theta_start=float(theta_start),
        theta_end=float(theta_end),
        r_min=r_min,
        r_max=r_max,
        radial_growth=(r_max / r_min) if r_min > 0 else math.inf,
        area_enclosed=area,
        fill_ratio=fill,
        kappa_min=float(s.kappa.min()),
        kappa_max=kmax,
        kappa_mean=float(s.kappa.mean()),
        min_bend_radius=(1.0 / kmax) if kmax > 0 else math.inf,
        turns=float((theta_end - theta_start) / (2.0 * math.pi)),
    )


# ---------------------------------------------------------------------------
# Comparison across families
# ---------------------------------------------------------------------------


def compare_families(
    specs: Sequence[Tuple[str, float]],
    theta_start: float,
    theta_end: float,
    total_length: float,
    n_samples: int = 401,
) -> List[FamilyMetrics]:
    """Evaluate several families at a common arc length.

    Args:
        specs: sequence of (family name, shape parameter) pairs.
        theta_start, theta_end: angular range.
        total_length: common arc length (m).
        n_samples: grid resolution.

    Returns:
        One FamilyMetrics per spec, in the order given.
    """
    out: List[FamilyMetrics] = []
    for name, shape in specs:
        fam = family_by_name(name, shape)
        out.append(
            family_metrics(fam, theta_start, theta_end, total_length, n_samples)
        )
    return out


def pareto_front(
    items: Sequence[object],
    objectives: Sequence[Tuple[str, bool]],
) -> List[object]:
    """Non-dominated subset of `items` under the given objectives.

    Args:
        items: objects carrying the objective attributes.
        objectives: sequence of (attribute name, maximize) pairs.  An
            item is dominated when another is at least as good in every
            objective and strictly better in at least one.

    Returns:
        The non-dominated items, in input order.
    """
    if not items:
        return []
    if not objectives:
        return list(items)

    def key(obj) -> Tuple[float, ...]:
        vals = []
        for attr, maximize in objectives:
            v = float(getattr(obj, attr))
            vals.append(-v if maximize else v)
        return tuple(vals)

    keys = [key(it) for it in items]
    front: List[object] = []
    for i, it in enumerate(items):
        ki = keys[i]
        dominated = False
        for j, kj in enumerate(keys):
            if i == j:
                continue
            if all(a <= b for a, b in zip(kj, ki)) and any(a < b for a, b in zip(kj, ki)):
                dominated = True
                break
        if not dominated:
            front.append(it)
    return front


def family_landscape(
    theta_start: float,
    theta_end: float,
    total_length: float,
    shape_values: Optional[Dict[str, Sequence[float]]] = None,
    n_samples: int = 401,
) -> List[FamilyMetrics]:
    """Sweep the shape parameter of every family at a common arc length.

    This is the "performance landscape" of innovation #2: one row per
    (family, shape parameter) pair, each normalized to the same arc
    length, so the metrics are directly comparable.

    Args:
        theta_start, theta_end: angular range.
        total_length: common arc length (m).
        shape_values: shape parameters to sweep per family.  Defaults
            to a sensible range for each family.
        n_samples: grid resolution.

    Returns:
        A list of FamilyMetrics.
    """
    if shape_values is None:
        shape_values = {
            "logarithmic": (0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
            "archimedean": (0.05, 0.1, 0.2, 0.4, 0.8, 1.6),
            "algebraic": (0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
        }
    out: List[FamilyMetrics] = []
    for name, values in shape_values.items():
        for v in values:
            fam = family_by_name(name, v)
            try:
                out.append(
                    family_metrics(fam, theta_start, theta_end, total_length, n_samples)
                )
            except ValueError:
                # Shape parameter incompatible with the theta range.
                continue
    return out
