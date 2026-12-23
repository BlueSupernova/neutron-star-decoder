"""Quarantined legacy API: empirical bandwidth/bootstrap stability ONLY.

The positive-support notch fixture (#131/#145) falsifies accuracy coverage:
0.080 nat reported versus 6.884 nat actual error at 40,000 samples. Neither
contraction nor bootstrap scatter controls smoothing bias. No output is an
error bound or confidence interval; no connection to nsinfer is permitted.
Legacy half_width/budget/converged fields describe the historical heuristic.
accepted is always False. Use diagnose_stability for exploratory diagnostics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Mapping, Sequence

import numpy as np

SCALES = (0.5, 1.0, 2.0)
CONV_RATIO = 0.5

Evaluator = Callable[[np.ndarray, float], Mapping[str, float]]
"""evaluate(indices_into_samples, bw_scale) -> {quantity name: value (e.g. log L or a log-L difference)}."""


@dataclass
class Certificate:
    name: str
    value: float                       # at bw_scale 1 on the full sample set
    ladder: dict[float, float]         # bw_scale -> value
    boot_sd: dict[float, float]        # bw_scale -> bootstrap s.d.
    alt: float | None
    half_width: float
    budget: float
    support_ok: bool
    accepted: bool
    converged: bool = False
    step_ratio: float = float("nan")
    reasons: list[str] = field(default_factory=list)

    empirical_stable: bool = False
    certification: str = "uncertified"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["kind"] = "empirical-stability-only"
        d["accuracy_bound"] = None
        d["ladder"] = {str(k): v for k, v in self.ladder.items()}
        d["boot_sd"] = {str(k): v for k, v in self.boot_sd.items()}
        return d


def certify(evaluate: Evaluator, n_samples: int, budget: float, n_boot: int = 20, seed: int = 0,
            scales: Sequence[float] = SCALES, alt: Mapping[str, float] | None = None,
            support_ok: Mapping[str, bool] | None = None) -> dict[str, Certificate]:
    if not np.isfinite(budget) or budget < 0 or n_samples < 1 or n_boot < 2:
        raise ValueError("finite nonnegative budget, positive samples and >=2 bootstrap draws required")
    if 1.0 not in scales:
        raise ValueError("the ladder must include bw_scale 1.0")
    rng = np.random.default_rng(seed)
    full = np.arange(n_samples)
    ladder = {h: dict(evaluate(full, h)) for h in scales}
    boots: dict[float, dict[str, list[float]]] = {h: {} for h in scales}
    for _ in range(n_boot):
        idx = rng.integers(0, n_samples, n_samples)
        for h in scales:
            for k, v in evaluate(idx, h).items():
                boots[h].setdefault(k, []).append(v)
    out = {}
    for k, v1 in ladder[1.0].items():
        lad = {h: float(ladder[h][k]) for h in scales}
        sd = {h: float(np.std(boots[h][k], ddof=1)) if n_boot > 1 else float("nan") for h in scales}
        reasons = []
        if not all(np.isfinite(list(lad.values()))):
            reasons.append("non-finite value on the ladder")
        spread = max(abs(lad[h] - v1) for h in scales)
        hw = spread + 2 * max(sd.values())
        a = None if alt is None or k not in alt else float(alt[k])
        if a is not None:
            hw += abs(a - v1)
        conv, ratio = True, float("nan")
        if {0.5, 1.0, 2.0} <= set(scales):
            fine, coarse = abs(lad[0.5] - v1), abs(v1 - lad[2.0])
            noise = 2 * max(sd.values()) if np.isfinite(max(sd.values())) else 0.0
            ratio = fine / coarse if coarse > 0 else float("inf")
            conv = (fine <= noise and coarse <= noise) or ratio <= CONV_RATIO
            if not conv:
                reasons.append(f"ladder contraction check failed (step ratio {ratio:.2f} > {CONV_RATIO}; "
                               "structure finer than the smallest bandwidth cannot be excluded)")
        else:
            conv = False
            reasons.append("convergence test needs bw_scales 0.5, 1 and 2")
        sup = False if support_ok is None else bool(support_ok.get(k, False))
        if not sup:
            reasons.append("integration nodes lack empirical sample support")
        if not np.isfinite(hw) or hw > budget:
            reasons.append(f"heuristic spread {hw:.3g} exceeds diagnostic budget {budget:.3g}")
        stable = not reasons
        reasons.append("accuracy certification withdrawn: heuristic spread does not bound bias")
        out[k] = Certificate(k, float(v1), lad, sd, a, float(hw), budget, sup, False, conv, ratio, reasons, stable)
    return out


# Preferred name; certify remains only for historical replay compatibility.
diagnose_stability = certify

# Curated distribution API; generated without modifying kernels.
__all__ = ['Certificate', 'diagnose_stability', 'certify']
__api_stability__ = {'Certificate': 'experimental', 'diagnose_stability': 'experimental', 'certify': 'experimental'}
