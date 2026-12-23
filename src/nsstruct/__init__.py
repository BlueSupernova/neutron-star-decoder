"""Spherical relativistic stars in the pseudo-enthalpy formulation (Lindblom 1992).

One integration from the center (h = h_c) to the surface (h = 0) gives, simultaneously:
  r, m                         TOV structure
  y                            tidal perturbation (Hinderer), with exact jump terms
                               Delta y = -4 pi r^3 Delta eps / (m + 4 pi r^3 P) at first-order interfaces and at a
                               self-bound surface (Damour & Nagar 2009; Postnikov et al. 2010)
  wbar, u = r^4 j wbar'        slow-rotation frame dragging (Hartle 1967); I = J / Omega
  K_i                          layer moments of inertia between declared enthalpy boundaries (e.g. crust-core)
Units: km and MeV fm^-3 (converted to km^-2). Masses returned in Msun, I in Msun km^2 and g cm^2.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar

from nsunits import GM_SUN_KM, MEVFM3_TO_KM2, M_SUN_G

from .diagnostics import DiagnosticEOS, diagnostic_reason

MSUN_KM2_TO_GCM2 = M_SUN_G * 1e10  # (Msun km^2) -> g cm^2


@dataclass
class Star:
    pc: float          # central pressure [MeV fm^-3]
    mass: float        # [Msun]
    radius: float      # [km]
    love_lambda: float
    k2: float
    inertia: float     # [g cm^2]
    diagnostic_reason: str | None = field(default=None, kw_only=True)
    physical_validated: bool = field(default=False, init=False)
    layer_inertia: dict = field(default_factory=dict)  # name -> [g cm^2]

    @property
    def compactness(self) -> float:
        return self.mass * GM_SUN_KM / self.radius

    @property
    def inertia_bar(self) -> float:
        """Dimensionless I / M^3 (geometrized)."""
        return self.inertia / MSUN_KM2_TO_GCM2 / (self.mass * GM_SUN_KM) ** 3 * GM_SUN_KM


def _love_k2_closed(c, y, log):
    return (8 * c**5 / 5) * (1 - 2 * c) ** 2 * (2 + 2 * c * (y - 1) - y) / (
        2 * c * (6 - 3 * y + 3 * c * (5 * y - 8))
        + 4 * c**3 * (13 - 11 * y + c * (3 * y - 2) + 2 * c * c * (1 + y))
        + 3 * (1 - 2 * c) ** 2 * (2 - y + 2 * c * (y - 1)) * log(1 - 2 * c))


def love_k2(c: float, y: float) -> float:
    """Tidal Love number k2 from compactness c = M/R and y = R H'/H at the surface (Hinderer 2008, Eq. 23).

    The closed form loses about 4 log10(1/c) digits to cancellation, so for c < 0.02 it is evaluated in
    60-digit arithmetic, and for c < 1e-9 the Newtonian limit (2 - y) / (2 (y + 3)) is returned.
    """
    if c < 1e-9:
        return (2 - y) / (2 * (y + 3))
    if c < 0.02:
        import mpmath as mp

        with mp.workdps(60):
            return float(_love_k2_closed(mp.mpf(c), mp.mpf(y), mp.log))
    return float(_love_k2_closed(c, y, np.log))


def _rhs(h: float, s: np.ndarray, eos, n_layers: int, weights: Sequence | None = None) -> np.ndarray:
    r, m, y, w, u = s[:5]
    p, e, dedp = checked_state(eos, h)
    p *= MEVFM3_TO_KM2
    e *= MEVFM3_TO_KM2
    denom = m + 4 * np.pi * r**3 * p
    drdh = -r * (r - 2 * m) / denom
    f = 1 - 2 * m / r
    big_f = (1 - 4 * np.pi * r * r * (e - p)) / f
    r2q = 4 * np.pi * r * r * (5 * e + 9 * p + (e + p) * dedp) / f - 6 / f - 4 * denom**2 / (r * r * f * f)
    dydr = -(y * y + y * big_f + r2q) / r
    jt = np.exp(h) * np.sqrt(f)  # j up to a constant factor (cancels in the homogeneous wbar equation)
    dwdr = u / (r**4 * jt)
    dudr = 16 * np.pi * r**5 * (e + p) * jt * w / (r - 2 * m)
    dkdr = (8 * np.pi / 3) * r**4 * (e + p) * np.exp(h) / np.sqrt(f) * w  # Hartle integrand (up to constants)
    out = [drdh, 4 * np.pi * r * r * e * drdh, dydr * drdh, dwdr * drdh, dudr * drdh]
    if weights is None or not any(w_ is not None for w_ in weights):
        return np.array(out + [dkdr * drdh] * n_layers)
    nb = eos.n_of_h(h)
    return np.array(out + [dkdr * drdh * (1.0 if w_ is None else float(w_(nb))) for w_ in weights])


def check_causal_center(eos, pc: float) -> None:
    """Check declared domain, center/surface consistency and causality. No physical certification."""
    for name in ("eval", "h_of_p", "n_of_h"):
        if not callable(getattr(eos, name, None)):
            raise ValueError(f"ColdEOS requires callable {name}")
    for name in ("label", "surface_eps", "jumps"):
        if not hasattr(eos, name):
            raise ValueError(f"ColdEOS requires {name}")
    if isinstance(pc, (bool, np.bool_)) or not np.isscalar(pc) or not np.isfinite(pc) or pc <= 0:
        raise ValueError("central pressure must be finite and positive in MeV fm^-3")
    for name in ("p_max", "h_max"):
        value = getattr(eos, name, None)
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"EOS {name} must be finite and positive")
    if pc > eos.p_max:
        raise ValueError(f"central pressure {pc} exceeds EOS table/segment maximum {eos.p_max}; no extrapolation")
    hc = eos.h_of_p(pc)
    if not np.isscalar(hc) or not np.isfinite(hc) or not 0 < hc <= eos.h_max:
        raise ValueError("central enthalpy outside EOS domain")
    p, _, _ = checked_state(eos, hc)
    if not np.isclose(p, pc, rtol=1e-4, atol=1e-10):
        raise ValueError("EOS center pressure/enthalpy inverse is inconsistent")
    ps, es, _ = checked_state(eos, 0.)
    if not np.isfinite(eos.surface_eps) or eos.surface_eps < 0 or not np.isclose(ps, 0., atol=1e-10):
        raise ValueError("EOS must reach a finite zero-pressure surface")
    if not np.isclose(es, eos.surface_eps, rtol=1e-7, atol=1e-8):
        raise ValueError("EOS surface density inconsistent with surface_eps")
    seen = set()
    for hj, pj, de in eos.jumps:
        if not np.isfinite([hj, pj, de]).all() or not 0 < hj < eos.h_max or pj <= 0 or de <= 0 or hj in seen:
            raise ValueError("invalid or duplicate phase interface")
        seen.add(hj)
        po, eo, _ = checked_state(eos, np.nextafter(hj, 0.))
        pi, ei, _ = checked_state(eos, np.nextafter(hj, eos.h_max))
        if not (np.isclose(po, pj, rtol=1e-6) and np.isclose(pi, pj, rtol=1e-6)
                and np.isclose(ei-eo, de, rtol=1e-5, atol=1e-7)):
            raise ValueError("phase interface inconsistent with one-sided EOS limits")
    if diagnostic_reason(eos) is None:
        lim = getattr(eos, "p_causal_max", None)
        if lim is not None and (not np.isfinite(lim) or lim <= 0):
            raise ValueError("invalid causal pressure limit")
        if lim is not None and pc > lim * (1 + 1e-9):
            from nseos import AcausalEOSError
            raise AcausalEOSError(f"central pressure {pc:.6g} exceeds causal limit {lim:.6g}")


def center_step(eos, hc):
    """Keep the regular center series inside its phase, even just above an interface."""
    gaps = [hc-hj for hj, _, _ in eos.jumps if hj < hc]
    return min([1e-6*hc] + [0.1*gap for gap in gaps])


def checked_state(eos, h):
    """Fail closed on invalid states at every evaluated ODE stage; not a continuum proof."""
    if not np.isscalar(h) or not np.isfinite(h) or not 0 <= h <= eos.h_max:
        raise ValueError("EOS evaluation outside enthalpy domain")
    p, e, dedp = eos.eval(h)
    if any(isinstance(v, (bool, np.bool_)) or not np.isscalar(v) for v in (p, e, dedp)):
        raise ValueError("EOS state must contain numeric scalars")
    if not np.isfinite([p, e, dedp]).all() or p < 0 or e < 0 or (h > 0 and e <= 0) or dedp < 0:
        raise ValueError("EOS returned invalid finite-state thermodynamics")
    if h > 0 and diagnostic_reason(eos) is None and dedp < 1 - 1e-8:
        from nseos import AcausalEOSError
        raise AcausalEOSError("EOS evaluated sound speed exceeds light speed")
    return p, e, dedp


def solve_star(eos, pc: float, layers: dict[str, tuple] | None = None, rtol: float = 1e-8) -> Star:
    """Integrate one star.

    `layers` maps name -> (h_low, h_high) or (h_low, h_high, weight(n_B)): the Hartle moment-of-inertia integral
    restricted to that enthalpy interval, optionally weighted by a function of baryon density (e.g. the free
    neutron fraction of the inner crust). Layer values are returned in g cm^2.
    """
    check_causal_center(eos, pc)
    layers = layers or {}
    names = list(layers)
    weights = [layers[nm][2] if len(layers[nm]) > 2 else None for nm in names]
    hc = eos.h_of_p(pc)
    p0, e0, _ = checked_state(eos, hc)
    pcg, ecg = p0 * MEVFM3_TO_KM2, e0 * MEVFM3_TO_KM2
    dh = center_step(eos, hc)
    r1 = np.sqrt(3 * dh / (2 * np.pi * (ecg + 3 * pcg)))
    state = np.array([r1, 4 * np.pi / 3 * ecg * r1**3, 2.0, 1.0, 16 * np.pi / 5 * (ecg + pcg) * r1**5]
                     + [0.0] * len(names))
    h_now = hc - dh
    stops = {0.0}
    for hj, _, _ in eos.jumps:
        if hj < h_now:
            stops.add(hj)
    for spec in layers.values():
        stops.update(x for x in spec[:2] if 0 < x < h_now)
    jump_at = {hj: (pj, de) for hj, pj, de in eos.jumps}
    for h_stop in sorted(stops, reverse=True):
        mid = 0.5 * (h_now + h_stop)
        active = [i for i, nm in enumerate(names) if layers[nm][0] <= mid <= layers[nm][1]]

        def rhs(h, s):
            # Select the phase interior at exact integration endpoints.
            he = h
            if h_now in jump_at and h >= h_now:
                he = np.nextafter(h_now, h_stop)
            if h_stop in jump_at and h <= h_stop:
                he = np.nextafter(h_stop, h_now)
            d = _rhs(he, s, eos, len(names), weights)
            for i in range(len(names)):
                if i not in active:
                    d[5 + i] = 0.0
            return d
        sol = solve_ivp(rhs, (h_now, h_stop), state, method="DOP853", rtol=rtol, atol=1e-14)
        if not sol.success:
            raise RuntimeError(sol.message)
        state = sol.y[:, -1].copy()
        h_now = h_stop
        if h_stop in jump_at:
            pj, de = jump_at[h_stop]
            r, m = state[0], state[1]
            state[2] -= 4 * np.pi * r**3 * de * MEVFM3_TO_KM2 / (m + 4 * np.pi * r**3 * pj * MEVFM3_TO_KM2)
    r, m, y, w, u = state[:5]
    if eos.surface_eps > 0:
        y -= 4 * np.pi * r**3 * eos.surface_eps * MEVFM3_TO_KM2 / m
    c = m / r
    k2 = love_k2(c, y)
    jfac = np.sqrt(1 - 2 * c)          # j_tilde(R) = sqrt(1-2M/R); true j(R) = 1
    j_ang = u / (6 * jfac)             # J = R^4 wbar'(R) / 6 with true j
    omega = w + 2 * j_ang / r**3
    inertia = j_ang / omega            # km^3 (geometrized) == Msun km^2 after / GM_SUN_KM
    to_gcm2 = MSUN_KM2_TO_GCM2 / GM_SUN_KM
    layer = {nm: float(state[5 + i] / jfac / omega * to_gcm2) for i, nm in enumerate(names)}
    return Star(pc, m / GM_SUN_KM, r, float(2 * k2 / (3 * c**5)), float(k2), float(inertia * to_gcm2), layer, diagnostic_reason=diagnostic_reason(eos))


class StarSequence(list):
    """Solved stars in the order requested, plus ``failures``: (central pressure, reason) for each star that did not
    solve. Slicing or copying to a plain list drops ``failures``."""

    def __init__(self, stars=(), failures=()):
        super().__init__(stars)
        self.failures = list(failures)


def sequence(eos, pcs: Sequence[float], **kw) -> StarSequence:
    """Solve one star per central pressure. Failed stars are left out, listed in ``.failures`` and announced with a
    RuntimeWarning. For a branch search with refinement and a completeness status, use ``nsstruct.branches.scan``."""
    out = StarSequence()
    for pc in pcs:
        try:
            out.append(solve_star(eos, pc, **kw))
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            out.failures.append((float(pc), f"{type(exc).__name__}: {exc}"))
    if out.failures:
        warnings.warn(f"{len(out.failures)} of {len(out) + len(out.failures)} stars failed (first at P_c = "
                      f"{out.failures[0][0]:.4g} MeV fm^-3: {out.failures[0][1]}); see .failures", RuntimeWarning,
                      stacklevel=2)
    return out


def stable_branches(stars: list[Star]) -> list[list[Star]]:
    """Segments with dM/dPc > 0 (static stability criterion for barotropic, rapid conversion).

    Stars must be in order of increasing central pressure. A branch is never continued across a central pressure listed
    in ``stars.failures``. A plain list has no failure record, so gaps in it cannot be detected."""
    if any(not b.pc > a.pc for a, b in zip(stars[:-1], stars[1:])):
        raise ValueError("stars must be in order of strictly increasing central pressure")
    failed = [pc for pc, _ in getattr(stars, "failures", [])]
    out, cur = [], []
    for a, b in zip(stars[:-1], stars[1:]):
        if b.mass > a.mass and not any(a.pc < pc < b.pc for pc in failed):
            cur.append(a)
        elif cur:
            cur.append(a)
            out.append(cur)
            cur = []
    if cur:
        cur.append(stars[-1])
        out.append(cur)
    return [b for b in out if len(b) >= 2]


def max_mass(eos, p_lo: float = 50.0, p_hi: float | None = None, n_scan: int = 48, require_complete: bool = True,
             open_ended_ok: bool = False) -> Star:
    """Global maximum-mass *turning point*. v0.3 (post-audit F06): uses the convergence-aware census
    ``nsstruct.branches.scan`` (v0.2 used a fixed 32-point scan that could miss narrow local maxima).

    Raises IncompleteCensusError if the census is not converged (``require_complete``), and ValueError if the
    highest maximum is only the end of the scanned or causal range (``open_ended_ok=False``): a sequence still rising
    at the causal limit has no turning-point M_max within the EOS."""
    from .branches import scan
    seq = scan(eos, p_lo, p_hi, n=n_scan, require_complete=require_complete)
    top = max(seq.branches, key=lambda b: b.m_hi) if seq.branches else None
    if top is None:
        raise ValueError("no stable branch found in the scanned range")
    if top.open_ended and not open_ended_ok:
        raise ValueError(f"the most massive branch is still rising at P_c = {np.exp(top.lnpc_hi):.4g} MeV fm^-3 "
                         f"({seq.status.limited_by}); no turning-point maximum mass in range")
    return solve_star(eos, float(np.exp(top.lnpc_hi)))


def star_of_mass(eos, mass: float, p_lo: float = 2.0, p_hi: float | None = None, branch: int | None = None,
                 require_complete: bool = True, **kw) -> Star:
    """Stable star of a given mass. Uses the v0.3 census, so a mass on two stable branches raises AmbiguousMassError
    unless ``branch`` is given, and an unconverged census raises IncompleteCensusError (``require_complete``)."""
    from .branches import scan
    seq = scan(eos, p_lo, p_hi, n=48, require_complete=require_complete)
    return seq.star_of_mass(mass, branch=branch, allow_incomplete=not require_complete, **kw)


def i_love_fit(lam: float) -> float:
    """Yagi & Yunes 2013 (Science 341, 365) I-Love fit: ln Ibar = sum a_i (ln Lambda)^i (~1% for nucleonic EOSs)."""
    x = np.log(lam)
    return float(np.exp(1.47 + 0.0817 * x + 0.0149 * x**2 + 2.87e-4 * x**3 - 3.64e-5 * x**4))


@dataclass
class Profile:
    """Radial profile of one star: r [km], m [km], h, P and eps [MeV fm^-3], n_B [fm^-3], e^Phi, dV/dr [km^2]."""
    r: np.ndarray
    m: np.ndarray
    h: np.ndarray
    p: np.ndarray
    eps: np.ndarray
    n: np.ndarray
    exp_phi: np.ndarray
    dvdr: np.ndarray
    mass: float
    radius: float
    diagnostic_reason: str | None = None
    physical_validated: bool = field(default=False, init=False)


def profile(eos, pc: float, n_points: int = 600, rtol: float = 1e-9) -> Profile:
    """Structure on an enthalpy grid from center to surface (no tidal/rotation terms).

    e^Phi = sqrt(1 - 2M/R) e^(-h) (barotropic identity nu = nu_R - 2h); proper volume dV = 4 pi r^2 dr / sqrt(1-2m/r).
    """
    check_causal_center(eos, pc)
    if eos.jumps:
        raise ValueError("profile requires a smooth EOS; use profile_layers for phase interfaces")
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
    hs = np.linspace(hc - dh, 0.0, n_points)
    sol = solve_ivp(rhs, (hc - dh, 0.0), [r1, 4 * np.pi / 3 * ecg * r1**3], t_eval=hs, method="DOP853",
                    rtol=rtol, atol=1e-14)
    if not sol.success:
        raise RuntimeError(sol.message)
    r, m = sol.y
    vals = np.array([checked_state(eos, h)[:2] for h in hs])
    n = np.array([eos.n_of_h(h) for h in hs])
    big_m, big_r = m[-1], r[-1]
    exp_phi = np.sqrt(1 - 2 * big_m / big_r) * np.exp(-hs)
    dvdr = 4 * np.pi * r**2 / np.sqrt(1 - 2 * m / r)
    return Profile(r, m, hs, vals[:, 0], vals[:, 1], n, exp_phi, dvdr, big_m / GM_SUN_KM, big_r, diagnostic_reason(eos))

# Curated distribution API; generated without modifying kernels.
__all__ = ['Star', 'solve_star', 'StarSequence', 'sequence', 'stable_branches', 'max_mass', 'star_of_mass', 'love_k2', 'i_love_fit', 'Profile', 'profile', 'DiagnosticEOS']
__api_stability__ = {'Star': 'provisional', 'solve_star': 'provisional', 'StarSequence': 'provisional', 'sequence': 'provisional', 'stable_branches': 'provisional', 'max_mass': 'provisional', 'star_of_mass': 'provisional', 'love_k2': 'provisional', 'i_love_fit': 'provisional', 'Profile': 'provisional', 'profile': 'provisional', 'DiagnosticEOS': 'experimental'}
