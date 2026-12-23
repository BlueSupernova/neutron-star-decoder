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

Lowest-mode guarantee. Write the system as xi' = -a xi + b eta, eta' = -A(s) xi + c eta with eta = -Delta P and b > 0.
The coefficient A(s) increases with s. If A(s) <= 0 at every radius, xi and eta both start positive and neither can
reach zero, so Delta P cannot vanish at the surface and no mode lies at or below s; ``lowest_mode_bound`` returns the
largest such s. (The rapid-conversion jump xi -> xi + k eta has k >= 0 for Delta eps >= 0, so it keeps both signs.)
For larger s, xi only ever crosses zero in one direction, so a trial s with no zero of xi and Delta P < 0 at the surface
has no mode below it. ``fundamental_mode`` checks that condition just below the root it returns.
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


def lowest_mode_bound(bg: dict) -> float:
    """A value of s [km^-2] at or below which no radial mode exists (proof in the module docstring)."""
    return min(float(np.min(-g.apx0 / g.apxs)) for g in bg["segs"])


def shoot(bg: dict, s: np.ndarray, conversion: str = "rapid"):
    """Vectorized RK4; returns (Delta P_surface / |Delta P_center|, xi_surface, nodes). Nodes are zeros of xi,
    including a sign change across a rapid-conversion interface."""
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
            xn = xi - dp / (r * pp_in) + dp / (r * pp_out)
            nodes += np.sign(xn) != np.sign(xi)
            xi = xn
    return dp / abs(bg["dp0"]), xi, nodes


def fundamental_mode(eos, pc: float, conversion: str = "rapid", s_lo: float | None = None, s_hi: float = 4e-2,
                     n_grid: int = 200, n_steps: int = 3000, h_surf_frac: float = 1e-8) -> RadialResult:
    """Lowest radial mode: first sign change of the surface Delta P in s = omega^2/(1 - 2M/R) [km^-2], refined by
    repeated vectorized subdivision to ~1e-12 of the bracket.

    By default the search starts at ``lowest_mode_bound``, below which no mode exists. A caller's ``s_lo`` is used as
    given. Either way the result is checked to be the lowest mode; if a lower one was skipped, an explicit ``s_lo``
    raises ValueError and the default search raises RuntimeError. omega^2 < 0 means the star is unstable.

    Until 2026-12-23 the default was s_lo = -4e-3, widened only when *no* root was found. Strongly unstable stars have
    their fundamental mode below that, so the first overtone was returned as if the star were stable."""
    if conversion not in ("rapid", "slow"):
        raise ValueError(conversion)
    bg = background(eos, pc, n_steps, h_surf_frac)
    lo = lowest_mode_bound(bg) if s_lo is None else float(s_lo)
    hi = float(s_hi)
    if not (np.isfinite([lo, hi]).all() and lo < hi):
        raise ValueError(f"need finite s_lo < s_hi, got [{lo:.3g}, {hi:.3g}]")
    # Compact hybrid stars can have the fundamental above the default s_hi (v0.3 census), so the upper end is doubled
    # until a root is bracketed. If the lowest-mode check fails, two roots shared a grid cell: refine and repeat.
    for attempt in range(3):
        found = _first_root(bg, lo, hi, n_grid * 8**attempt, conversion)
        if found is None:
            raise ValueError(f"no fundamental-mode root bracketed above s = {lo:.3g} km^-2 after widening")
        s0, below = found
        v, _, nodes = shoot(bg, np.array([below]), conversion)
        if v[0] < 0 and nodes[0] == 0:
            break
        if s_lo is not None:
            raise ValueError(f"s_lo = {s_lo:.3g} km^-2 lies above a lower mode; omit it to search from the proven bound")
    else:
        raise RuntimeError("could not isolate the lowest radial mode; increase n_grid or n_steps")
    xi_s = shoot(bg, np.array([s0]), conversion)[1]
    om2 = s0 * (1 - 2 * bg["m"] / bg["r"])
    f = np.sqrt(om2) / (2 * np.pi) / KM_TO_S if om2 > 0 else float("nan")
    return RadialResult(float(om2), float(f), float(xi_s[0]), int(nodes[0]), bg["diagnostic_reason"])


def _first_root(bg: dict, lo: float, hi: float, n_grid: int, conversion: str) -> tuple[float, float] | None:
    """(root, a point just below it) for the first sign change above ``lo``, or None. The second value stays about
    1e-6 of the bracket away from the root, where counting zeros of xi is not limited by rounding at the surface."""
    for _ in range(7):
        grid = np.linspace(lo, hi, n_grid)
        v = shoot(bg, grid, conversion)[0]
        idx = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        if len(idx):
            break
        hi = 2 * hi if hi > 0 else 4e-2
    else:
        return None
    span, below = hi - lo, None
    a, b = grid[idx[0]], grid[idx[0] + 1]
    for _ in range(8):
        if below is None or b - a > 1e-6 * span:
            below = a
        if b - a < 1e-13 * span:
            break
        grid = np.linspace(a, b, 33)
        v = shoot(bg, grid, conversion)[0]
        idx = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        if not len(idx):
            break
        a, b = grid[idx[0]], grid[idx[0] + 1]
    return float(0.5 * (a + b)), float(below)

# Curated distribution API; generated without modifying kernels.
__all__ = ['RadialResult', 'fundamental_mode']
__api_stability__ = {'RadialResult': 'experimental', 'fundamental_mode': 'experimental'}
