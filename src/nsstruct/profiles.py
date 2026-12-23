"""Radial profiles that respect first-order interfaces and self-bound surfaces (v0.2, 2026-10-31).

v0.1 ``nsstruct.profile`` sampled a uniform enthalpy grid straight through a Maxwell jump, so the jump was smeared
over one grid cell and ``n_B`` on the high-density side came back NaN. ``profile_layers`` integrates each phase
separately, stops exactly at every declared jump, and returns one ``Layer`` per phase with both interface values
(radius, pressure, eps on each side). Within a layer the arrays are smooth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from . import checked_state, center_step
from .diagnostics import diagnostic_reason
from nsunits import GM_SUN_KM, MEVFM3_TO_KM2


@dataclass
class Layer:
    r: np.ndarray        # km
    m: np.ndarray        # km
    h: np.ndarray
    p: np.ndarray        # MeV fm^-3
    eps: np.ndarray      # MeV fm^-3
    n: np.ndarray        # fm^-3 (NaN where the EOS does not define n_B)


@dataclass
class LayeredProfile:
    layers: list[Layer]               # center first
    interfaces: list[dict]            # r, P, eps_inner, eps_outer at each jump (center to surface order)
    mass: float                       # Msun
    radius: float                     # km
    surface_eps: float                # MeV fm^-3 (nonzero for self-bound matter)

    diagnostic_reason: str | None = None
    physical_validated: bool = field(default=False, init=False)

    def concat(self) -> Layer:
        return Layer(*[np.concatenate([getattr(l, f) for l in self.layers]) for f in ("r", "m", "h", "p", "eps", "n")])

    def baryon_number(self) -> float:
        """Total baryon number (proper-volume integral of n_B) where n_B is defined; NaN otherwise."""
        tot = 0.0
        for l in self.layers:
            if np.any(~np.isfinite(l.n)):
                return float("nan")
            dv = 4 * np.pi * l.r**2 / np.sqrt(1 - 2 * l.m / l.r)
            tot += abs(np.trapezoid(l.n * dv, l.r))
        return tot * 1e54  # km^3 -> fm^3 is 1e54


def profile_layers(eos, pc: float, n_per_layer: int = 300, rtol: float = 1e-10) -> LayeredProfile:
    from . import check_causal_center
    check_causal_center(eos, pc)
    if isinstance(n_per_layer, bool) or not isinstance(n_per_layer, (int, np.integer)) or n_per_layer < 2:
        raise ValueError("n_per_layer must be an integer >= 2")
    hc = eos.h_of_p(pc)
    p0, e0, _ = checked_state(eos, hc)
    pcg, ecg = p0 * MEVFM3_TO_KM2, e0 * MEVFM3_TO_KM2
    dh = center_step(eos, hc)
    r1 = np.sqrt(3 * dh / (2 * np.pi * (ecg + 3 * pcg)))

    def rhs(h, s):
        r, m = s
        p, e, _ = checked_state(eos, h)
        p, e = p * MEVFM3_TO_KM2, e * MEVFM3_TO_KM2
        drdh = -r * (r - 2 * m) / (m + 4 * np.pi * r**3 * p)
        return [drdh, 4 * np.pi * r * r * e * drdh]

    jumps = sorted([j for j in eos.jumps if 0 < j[0] < hc - dh], key=lambda j: -j[0])
    edges = [hc - dh] + [j[0] for j in jumps] + [0.0]
    state = [r1, 4 * np.pi / 3 * ecg * r1**3]
    layers, interfaces = [], []
    for k, (ha, hb) in enumerate(zip(edges[:-1], edges[1:])):
        # The ODE state belongs to exact endpoints. Only EOS evaluations take a
        # one-sided limit; shifting the output grid used to lose a thin shell at
        # each boundary and then reuse that off-interface state as if it were exact.
        hs = np.linspace(ha, hb, n_per_layer)
        def phase_h(h):
            if k and h >= ha:
                return np.nextafter(ha, hb)
            if k < len(jumps) and h <= hb:
                return np.nextafter(hb, ha)
            return h
        def phase_rhs(h, s):
            return rhs(phase_h(h), s)
        sol = solve_ivp(phase_rhs, (ha, hb), state, t_eval=hs, method="DOP853", rtol=rtol, atol=1e-14)
        if not sol.success:
            raise RuntimeError(sol.message)
        vals = np.array([checked_state(eos, phase_h(h))[:2] for h in hs])
        n = np.array([_safe_n(eos, phase_h(h)) for h in hs])
        layers.append(Layer(sol.y[0], sol.y[1], hs, vals[:, 0], vals[:, 1], n))
        state = [sol.y[0, -1], sol.y[1, -1]]
        if k < len(jumps):
            hj, pj, de = jumps[k]
            e_out = checked_state(eos, np.nextafter(hj, 0.0))[1]
            interfaces.append(dict(r=float(sol.y[0, -1]), p=float(pj), eps_inner=float(e_out + de),
                                   eps_outer=float(e_out), h=float(hj)))
    big_m, big_r = state[1], state[0]
    return LayeredProfile(layers, interfaces, big_m / GM_SUN_KM, big_r, float(getattr(eos, "surface_eps", 0.0)), diagnostic_reason(eos))


def _safe_n(eos, h: float) -> float:
    try:
        return float(eos.n_of_h(h))
    except (NotImplementedError, AttributeError):
        return float("nan")

# Curated distribution API; generated without modifying kernels.
__all__ = ['Layer', 'LayeredProfile', 'profile_layers']
__api_stability__ = {'Layer': 'provisional', 'LayeredProfile': 'provisional', 'profile_layers': 'provisional'}
