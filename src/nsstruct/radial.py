"""Radial oscillation modes of spherical relativistic stars, with first-order phase interfaces (v0.2, 2026-10-31).

Variables xi = Delta r / r and Delta P (Lagrangian pressure perturbation), time dependence e^{i omega t}.
Equations (Chanmugam 1977; in the form of Pereira, Flores & Lugones 2018, ApJ 860, 12, Eqs. 4-5; G = c = 1):
    dxi/dr  = -(1/r) (3 xi + Delta P / (Gamma P)) - P' xi / (eps + P)
    dDP/dr  = xi [omega^2 e^{lambda - nu} (eps + P) r - 4 P'] + xi [P'^2 r / (eps + P) - 8 pi e^lambda (eps + P) P r]
              + Delta P [P' / (eps + P) - 4 pi (eps + P) r e^lambda]
with Delta P / (Gamma P) = Delta P (d eps/d P) / (eps + P): the adiabatic index of the barotropic beta-equilibrium EOS
(equilibrium index; frozen-composition indices are out of scope).
Boundary conditions: regular center Delta P = -3 Gamma P xi; free surface Delta P = 0.
Interface at a Maxwell jump (Haensel, Zdunik & Schaeffer 1989; Pereira et al. 2018):
    slow conversion   [xi] = 0,  [Delta P] = 0
    rapid conversion  [Delta P] = 0,  [xi - Delta P / (r P')] = 0   (P' jumps because eps jumps)
The equations were written from memory of these sources and are *validated by theorems*, not by transcription:
(i) for a smooth barotropic EOS omega_0^2 changes sign at the mass maximum; (ii) with a Maxwell jump and rapid
conversion the same holds; (iii) with slow conversion omega_0^2 > 0 just past the maximum (Pereira et al. 2018).
Numerics: background (r, m) from one DOP853 solve per phase on a fixed enthalpy grid; perturbations by vectorized
RK4 on that grid for many trial s = omega^2 / (1 - 2M/R) at once (e^{-nu} = e^{2h} / (1 - 2M/R)).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

from nsunits import C_CGS, MEVFM3_TO_KM2

KM_TO_S = 1e5 / C_CGS


@dataclass
class RadialResult:
    omega2_km: float          # omega^2 in km^-2 (geometrized)
    freq_hz: float            # omega/(2 pi) in Hz; NaN if omega^2 < 0
    xi_surface: float
    n_nodes: int
    diagnostic_reason: str | None = None
    physical_validated: bool = field(default=False, init=False)


@dataclass
class _Segment:
    step: np.ndarray          # h[i+2] - h[i] for RK4 steps (nodes at even indices, midpoints at odd)
    axx: np.ndarray
    axp: np.ndarray
    apx0: np.ndarray
    apxs: np.ndarray
    app: np.ndarray
    r_end: float
    pp_start: float
    pp_end: float


def background(eos, pc: float, n_steps: int = 3000, h_surf_frac: float = 1e-8):
    from . import check_causal_center, checked_state, center_step
    check_causal_center(eos, pc)
    hc = eos.h_of_p(pc)
    p0, e0, dedp0 = checked_state(eos, hc)
    pcg, ecg = p0 * MEVFM3_TO_KM2, e0 * MEVFM3_TO_KM2
    if dedp0 <= 0:
        raise ValueError("incompressible center (Gamma = infinity) is outside the scope of this solver")
    dh0 = center_step(eos, hc)
    r1 = np.sqrt(3 * dh0 / (2 * np.pi * (ecg + 3 * pcg)))

    def rhs(h, y):
        r, m = y
        p, e, _ = checked_state(eos, h)
        p, e = p * MEVFM3_TO_KM2, e * MEVFM3_TO_KM2
        drdh = -r * (r - 2 * m) / (m + 4 * np.pi * r**3 * p)
        return [drdh, 4 * np.pi * r * r * e * drdh]

    jumps = sorted([j for j in eos.jumps if h_surf_frac * hc < j[0] < hc - dh0], key=lambda j: -j[0])
    edges = [hc - dh0] + [j[0] for j in jumps] + [h_surf_frac * hc]
    span = edges[0] - edges[-1]
    state, segs = [r1, 4 * np.pi / 3 * ecg * r1**3], []
    side = 1e-12 * max(hc, 1.0)
    for k, (ha, hb) in enumerate(zip(edges[:-1], edges[1:])):
        nk = max(40, int(n_steps * (ha - hb) / span))
        u = np.linspace(0, 1, nk + 1)
        grid = hb + (ha - hb) * (1 - u) ** 3 if k == len(edges) - 2 else ha + (hb - ha) * u
        pts = np.empty(2 * nk + 1)
        pts[0::2], pts[1::2] = grid, 0.5 * (grid[1:] + grid[:-1])
        pts[0], pts[-1] = ha, hb
        pts = np.clip(pts, hb, ha)
        sol = solve_ivp(rhs, (ha, hb), state, t_eval=pts, method="DOP853", rtol=1e-11, atol=1e-16)
        if not sol.success:
            raise RuntimeError(sol.message)
        r, m = sol.y
        hh = np.clip(pts, hb + side, ha - (side if k else 0.0))
        ev = np.array([checked_state(eos, h) for h in hh])
        p, e, dedp = ev[:, 0] * MEVFM3_TO_KM2, ev[:, 1] * MEVFM3_TO_KM2, ev[:, 2]
        lam = 1.0 / (1 - 2 * m / r)
        pp = -(e + p) * (m + 4 * np.pi * r**3 * p) / (r * (r - 2 * m))
        drdh = -r * (r - 2 * m) / (m + 4 * np.pi * r**3 * p)
        segs.append(_Segment(
            step=pts[2::2] - pts[:-2:2], axx=(-3 / r - pp / (e + p)) * drdh, axp=(-dedp / ((e + p) * r)) * drdh,
            apx0=(-4 * pp + pp**2 * r / (e + p) - 8 * np.pi * lam * (e + p) * p * r) * drdh,
            apxs=(lam * np.exp(2 * pts) * (e + p) * r) * drdh, app=(pp / (e + p) - 4 * np.pi * (e + p) * r * lam) * drdh,
            r_end=float(r[-1]), pp_start=float(pp[0]), pp_end=float(pp[-1])))
        state = [r[-1], m[-1]]
    from .diagnostics import diagnostic_reason
    return dict(diagnostic_reason=diagnostic_reason(eos), physical_validated=False, segs=segs, n_jumps=len(jumps), r=state[0], m=state[1], dp0=-3 * (ecg + pcg) / dedp0)


def shoot(bg: dict, s: np.ndarray, conversion: str = "rapid"):
    """Vectorized RK4; returns (Delta P_surface / |Delta P_center|, xi_surface, nodes)."""
    s = np.atleast_1d(np.asarray(s, float))
    xi, dp = np.ones_like(s), np.full_like(s, bg["dp0"])
    nodes = np.zeros(s.shape, int)
    segs = bg["segs"]
    for k, g in enumerate(segs):
        for i in range(len(g.step)):
            j0, j1, j2, hstep = 2 * i, 2 * i + 1, 2 * i + 2, g.step[i]
            a0, a1, a2 = (g.apx0[j] + s * g.apxs[j] for j in (j0, j1, j2))
            k1x, k1p = g.axx[j0] * xi + g.axp[j0] * dp, a0 * xi + g.app[j0] * dp
            x2, p2 = xi + 0.5 * hstep * k1x, dp + 0.5 * hstep * k1p
            k2x, k2p = g.axx[j1] * x2 + g.axp[j1] * p2, a1 * x2 + g.app[j1] * p2
            x3, p3 = xi + 0.5 * hstep * k2x, dp + 0.5 * hstep * k2p
            k3x, k3p = g.axx[j1] * x3 + g.axp[j1] * p3, a1 * x3 + g.app[j1] * p3
            x4, p4 = xi + hstep * k3x, dp + hstep * k3p
            k4x, k4p = g.axx[j2] * x4 + g.axp[j2] * p4, a2 * x4 + g.app[j2] * p4
            xn = xi + hstep / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            dp = dp + hstep / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
            nodes += np.sign(xn) != np.sign(xi)
            xi = xn
        if k < bg["n_jumps"] and conversion == "rapid":
            r, pp_in, pp_out = g.r_end, g.pp_end, segs[k + 1].pp_start
            xi = xi - dp / (r * pp_in) + dp / (r * pp_out)
    return dp / abs(bg["dp0"]), xi, nodes


def fundamental_mode(eos, pc: float, conversion: str = "rapid", s_lo: float = -4e-3, s_hi: float = 4e-2,
                     n_grid: int = 200, n_steps: int = 3000, h_surf_frac: float = 1e-8) -> RadialResult:
    """Lowest radial mode: first sign change of the surface Delta P in s = omega^2/(1 - 2M/R) [km^-2] on
    [s_lo, s_hi], refined by repeated vectorized subdivision to ~1e-12 of the bracket."""
    if conversion not in ("rapid", "slow"):
        raise ValueError(conversion)
    bg = background(eos, pc, n_steps, h_surf_frac)
    # v0.3 (post-audit census, 2026-11-01): the default bracket s <= 4e-2 km^-2 was too narrow for compact hybrid
    # stars (slow conversion, n_t 0.3, j 1.2, cs2 1: s = 0.0424); the bracket is now widened geometrically (up to
    # 2^6 on each side) before giving up, so a missing root is a solver failure, never a silently narrow search.
    for _ in range(7):
        g0 = np.linspace(s_lo, s_hi, n_grid)
        v0 = shoot(bg, g0, conversion)[0]
        if np.any(np.sign(v0[:-1]) != np.sign(v0[1:])):
            break
        s_lo, s_hi = 2 * s_lo, 2 * s_hi
    a, b = s_lo, s_hi
    first = True
    for _ in range(8):
        grid = np.linspace(a, b, n_grid if first else 33)
        v = shoot(bg, grid, conversion)[0]
        idx = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        if not len(idx):
            if first:
                raise ValueError(f"no fundamental-mode root bracketed in [{s_lo:.3g}, {s_hi:.3g}] after widening")
            break
        a, b, first = grid[idx[0]], grid[idx[0] + 1], False
        if b - a < 1e-13 * (s_hi - s_lo):
            break
    s0 = 0.5 * (a + b)
    _, xi_s, nodes = shoot(bg, np.array([s0]), conversion)
    om2 = s0 * (1 - 2 * bg["m"] / bg["r"])
    f = np.sqrt(om2) / (2 * np.pi) / KM_TO_S if om2 > 0 else float("nan")
    return RadialResult(float(om2), float(f), float(xi_s[0]), int(nodes[0]), bg["diagnostic_reason"])

# Curated distribution API; generated without modifying kernels.
__all__ = ['RadialResult', 'fundamental_mode']
__api_stability__ = {'RadialResult': 'experimental', 'fundamental_mode': 'experimental'}
