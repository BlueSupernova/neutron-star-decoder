"""Stellar sequences with several stable branches: a convergence-aware branch census (v0.3, 2026-11-01).

History (kept). v0.1 found M_max by one bounded minimization; v0.2 scanned M(P_c) on a fixed log grid, refined
sign changes of the sampled slope, and *dropped* failed central pressures before differencing, so a turning-point
pair narrower than the grid spacing was invisible and a failed interval was silently bridged. Codex audit F06
(PR #75, ``branch-probe.py``) built a smooth fixture whose max/min pair sits between two of 48 nodes: v0.2 found one
branch with 48 points and two with 512. v0.2's docstring claimed every local maximum is found; that was not true.

v0.3 census (``scan``):
1. Seeds: a log grid of ``n`` central pressures on [pc_min, pc_max] plus clusters just above and below every
   first-order transition pressure of the EOS (where hybrid-star turning points arise physically).
2. Detection refinement: any interval whose sampled slope changes sign, or whose neighbours show curvature larger
   than ``tol_m`` allows, is trisected recursively down to ``min_dlnpc``.
3. Convergence: the census is repeated with every interval's midpoint added; the census is ``converged`` only if
   the number of branches is unchanged and every turning mass agrees to ``tol_turn`` between the two levels (up to
   ``max_levels`` doublings). Otherwise the status is ``incomplete``.
4. Failures are never bridged: the sequence is split into contiguous segments at failed integrations, turning points
   are sought only inside segments, and any failure inside [pc_min, pc_max] makes the census ``incomplete``.
5. Causality: pc_max is clipped to the EOS causal limit (``p_causal_max``); a sequence still rising there is
   open-ended (``limited_by='causality'``), not a turning point.

What ``converged`` means, stated plainly: no change of the branch census under one more level of uniform refinement,
given the declared resolution (``resolution``). It is not a proof that no narrower feature exists. Stability here is
the static criterion dM/dP_c > 0 (rapid conversion); slow-conversion stability needs ``nsstruct.radial``.

v0.4 (2026-11-01, final-audit F06, Codex PR #78). ``converged`` keeps the meaning above (refinement stability, not
exhaustive branch completeness: Codex's tanh fixtures of width 1e-3 / 1e-4 still hide a family while ``converged``;
that is a documented limit, not fixed here). Two public-interface hazards are closed:

* an open-ended branch end (scan or causal limit reached while M still rises, or a failed integration) is recorded in
  ``open_endpoints``, never in ``maxima``; ``maxima`` holds genuine turning points only (v0.3 appended open ends to
  ``maxima``, so ``max_mass`` could return a range end as if it were M_max);
* the inference conveniences ``max_mass``, ``max_mass_star``, ``stars_of_mass``, ``star_of_mass``, ``branch_curves``
  and ``branch_curves_full`` raise IncompleteCensusError unless the census is complete (``allow_incomplete=True`` is
  an explicit diagnostic opt-out on the methods). ``max_mass`` / ``max_mass_star`` additionally raise
  OpenEndedSequenceError when the most massive branch has no turning point. ``max_sampled_mass_diagnostic`` gives the
  largest sampled mass for display only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import Star, solve_star


class AmbiguousMassError(ValueError):
    """More than one stable star has the requested mass; pick a branch explicitly."""


class IncompleteCensusError(RuntimeError):
    """The branch census is not converged or has failed integrations; inference must not rely on it."""


class OpenEndedSequenceError(ValueError):
    """The most massive stable branch ends at the scan / causal range or a failure, not at a turning point."""


@dataclass
class Branch:
    index: int
    lnpc_lo: float
    lnpc_hi: float
    m_lo: float
    m_hi: float
    open_ended: bool = False      # rises until the end of the scanned range (no turning point found)

    def contains_mass(self, m: float) -> bool:
        return self.m_lo <= m <= self.m_hi


@dataclass
class CensusStatus:
    complete: bool
    reasons: list = field(default_factory=list)
    n_evaluations: int = 0
    levels: int = 0
    resolution: dict = field(default_factory=dict)
    limited_by: str | None = None

    @property
    def label(self) -> str:
        return "converged" if self.complete else "incomplete"


@dataclass
class StellarSequence:
    eos: object
    lnpc: np.ndarray
    mass: np.ndarray
    radius: np.ndarray
    maxima: list[tuple[float, float]] = field(default_factory=list)   # (ln P_c, M) at local maxima
    minima: list[tuple[float, float]] = field(default_factory=list)
    branches: list[Branch] = field(default_factory=list)
    failures: list[float] = field(default_factory=list)                # ln P_c values whose integration failed
    status: CensusStatus = field(default_factory=lambda: CensusStatus(False, ["not scanned"]))
    open_endpoints: list[tuple[float, float]] = field(default_factory=list)   # v0.4: (ln P_c, M) of open branch ends

    @property
    def complete(self) -> bool:
        return self.status.complete

    def require_complete(self) -> "StellarSequence":
        if not self.status.complete:
            raise IncompleteCensusError("branch census incomplete: " + "; ".join(self.status.reasons))
        return self

    def _guard(self, allow_incomplete: bool) -> None:
        if not allow_incomplete:
            self.require_complete()

    def _top_turning(self) -> tuple[float, float]:
        """(ln P_c, M) of the global maximum-mass turning point (v0.4: never an open end)."""
        self.require_complete()
        if not self.branches:
            raise ValueError("no stable branch in the census")
        top = max(self.branches, key=lambda b: b.m_hi)
        if top.open_ended:
            raise OpenEndedSequenceError(
                f"the most massive branch is still rising at P_c = {np.exp(top.lnpc_hi):.4g} MeV fm^-3 "
                f"({self.status.limited_by}); it has no turning-point maximum mass in range")
        if not self.maxima:
            raise OpenEndedSequenceError("no turning-point maximum in the census")
        return max(self.maxima, key=lambda t: t[1])

    @property
    def max_mass(self) -> float:
        """Global turning-point M_max; requires a complete census (v0.4)."""
        return self._top_turning()[1]

    @property
    def max_sampled_mass_diagnostic(self) -> float:
        """Largest sampled mass (display / diagnostics only: may be a range end, not a turning point)."""
        return float(np.max(self.mass)) if len(self.mass) else float("nan")

    def max_mass_star(self, **kw) -> Star:
        return solve_star(self.eos, float(np.exp(self._top_turning()[0])), **kw)

    def stars_of_mass(self, m: float, allow_incomplete: bool = False, **kw) -> list[tuple[int, Star]]:
        self._guard(allow_incomplete)
        out = []
        for b in self.branches:
            if not b.contains_mass(m):
                continue
            f = lambda lp: solve_star(self.eos, float(np.exp(lp)), rtol=1e-9).mass - m
            lp = brentq(f, b.lnpc_lo, b.lnpc_hi, xtol=1e-10)
            out.append((b.index, solve_star(self.eos, float(np.exp(lp)), **kw)))
        return out

    def star_of_mass(self, m: float, branch: int | None = None, allow_incomplete: bool = False, **kw) -> Star:
        sols = self.stars_of_mass(m, allow_incomplete=allow_incomplete, **kw)
        if branch is not None:
            sols = [s for s in sols if s[0] == branch]
        if not sols:
            raise ValueError(f"no stable star of mass {m} (branch={branch})")
        if len(sols) > 1:
            raise AmbiguousMassError(f"{len(sols)} stable stars of mass {m} on branches {[s[0] for s in sols]}")
        return sols[0][1]

    def branch_curves(self, n: int = 200, rtol: float = 1e-9,
                      allow_incomplete: bool = False) -> list[tuple[np.ndarray, np.ndarray]]:
        """(M, R) arrays per stable branch, masses increasing, sampled uniformly in ln P_c."""
        return [(m, r) for m, r, _ in self.branch_curves_full(n, rtol, allow_incomplete=allow_incomplete)]

    def branch_curves_full(self, n: int = 200, rtol: float = 1e-9,
                           allow_incomplete: bool = False) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """(M, R, Lambda) arrays per stable branch."""
        self._guard(allow_incomplete)
        out = []
        for b in self.branches:
            lps = np.linspace(b.lnpc_lo, b.lnpc_hi, n)
            st = [solve_star(self.eos, float(np.exp(lp)), rtol=rtol) for lp in lps]
            m = np.array([s.mass for s in st])
            r = np.array([s.radius for s in st])
            lam = np.array([s.love_lambda for s in st])
            keep = np.concatenate([[True], np.diff(m) > 0])
            out.append((m[keep], r[keep], lam[keep]))
        return out


def _mass(eos, lp: float, rtol: float = 1e-9) -> float:
    return solve_star(eos, float(np.exp(lp)), rtol=rtol).mass


def _transition_seeds(eos, lo: float, hi: float) -> list[float]:
    out = []
    for _, pj, _ in getattr(eos, "jumps", []):
        if pj <= 0:
            continue
        lp = float(np.log(pj))
        for off in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.2, 0.35, 0.5):
            for x in (lp + off, lp - off):
                if lo < x < hi:
                    out.append(x)
    return out


class _Sampler:
    def __init__(self, eos, rtol: float):
        self.eos, self.rtol = eos, rtol
        self.m: dict[float, float] = {}
        self.r: dict[float, float] = {}
        self.fail: set[float] = set()

    def __call__(self, lp: float) -> float | None:
        if lp in self.m:
            return self.m[lp]
        if lp in self.fail:
            return None
        try:
            s = solve_star(self.eos, float(np.exp(lp)), rtol=self.rtol)
        except (RuntimeError, ValueError, FloatingPointError, ZeroDivisionError):
            self.fail.add(lp)
            return None
        if not (np.isfinite(s.mass) and np.isfinite(s.radius)):
            self.fail.add(lp)
            return None
        self.m[lp], self.r[lp] = s.mass, s.radius
        return s.mass

    @property
    def n(self) -> int:
        return len(self.m) + len(self.fail)

    def nodes(self) -> np.ndarray:
        return np.array(sorted(set(self.m) | self.fail))


def _sgn(d: float, eps: float) -> int:
    return 0 if abs(d) <= eps else (1 if d > 0 else -1)


def _census(sampler: _Sampler, lps: np.ndarray, tol_m: float, min_dlnpc: float, max_evals: int, eps_m: float):
    """Detection refinement on the current node set; returns (sorted nodes, masses or NaN for failures)."""
    for lp in lps:
        sampler(lp)
    changed = True
    while changed and sampler.n < max_evals:
        changed = False
        x = sampler.nodes()
        mm = np.array([sampler.m.get(v, np.nan) for v in x])
        for i in range(len(x) - 1):
            a, b = x[i], x[i + 1]
            if b - a <= min_dlnpc or np.isnan(mm[i]) or np.isnan(mm[i + 1]):
                continue
            flag = False
            if i >= 1 and i + 2 < len(x) and np.isfinite(mm[i - 1]) and np.isfinite(mm[i + 2]):
                d0, d1, d2 = mm[i] - mm[i - 1], mm[i + 1] - mm[i], mm[i + 2] - mm[i + 1]
                sg = {_sgn(d, eps_m) for d in (d0, d1, d2)} - {0}
                if len(sg) > 1:
                    flag = True
                s0, s1, s2 = d0 / (x[i] - x[i - 1]), d1 / (b - a), d2 / (x[i + 2] - b)
                curv = max(abs(s1 - s0) / (b - x[i - 1]), abs(s2 - s1) / (x[i + 2] - a))
                if curv * (b - a) ** 2 / 8 > tol_m:
                    flag = True
            else:
                flag = True     # interval at an edge or next to a failure: always checked
            if flag:
                for t in (a + (b - a) / 3, a + 2 * (b - a) / 3):
                    sampler(t)
                changed = True
                if sampler.n >= max_evals:
                    break
    x = sampler.nodes()
    return x, np.array([sampler.m.get(v, np.nan) for v in x])


def _extrema(ms: np.ndarray, eps: float) -> tuple[int, list[tuple[int, str]]]:
    """Prominence-based extrema of a sampled sequence: a maximum is recorded only once the mass has fallen more than
    eps below it (and a minimum once it has risen more than eps), so integrator noise of size < eps creates none.
    Returns (initial direction +1/-1/0, [(index, 'max'|'min'), ...])."""
    out: list[tuple[int, str]] = []
    direction, first, i_hi, i_lo, i_ext = 0, 0, 0, 0, 0
    for k in range(1, len(ms)):
        if direction == 0:
            if ms[k] > ms[i_hi]:
                i_hi = k
            if ms[k] < ms[i_lo]:
                i_lo = k
            if ms[i_hi] - ms[i_lo] > eps:
                direction = 1 if i_hi > i_lo else -1
                first = direction
                i_ext = i_hi if direction == 1 else i_lo
                if direction == 1 and i_lo > 0:
                    out.append((i_lo, "min"))
                if direction == -1 and i_hi > 0:
                    out.append((i_hi, "max"))
        elif direction == 1:
            if ms[k] > ms[i_ext]:
                i_ext = k
            elif ms[i_ext] - ms[k] > eps:
                out.append((i_ext, "max"))
                direction, i_ext = -1, k
        else:
            if ms[k] < ms[i_ext]:
                i_ext = k
            elif ms[k] - ms[i_ext] > eps:
                out.append((i_ext, "min"))
                direction, i_ext = 1, k
    return first, out, direction


def _turning_points(eos, x: np.ndarray, mm: np.ndarray, refine_rtol: float, eps_m: float):
    """Turning points inside contiguous successful segments (never across a failed node).
    Returns (maxima, minima, per-segment branch specs [(lp0, m0, lp1, m1, open_end)])."""
    maxima, minima, specs = [], [], []
    ok = np.isfinite(mm)
    segs, i = [], 0
    while i < len(x):
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(x) and ok[j + 1]:
            j += 1
        segs.append((i, j))
        i = j + 1
    for i0, j0 in segs:
        xs, ms = x[i0:j0 + 1], mm[i0:j0 + 1]
        first, ext, last_dir = _extrema(ms, eps_m)
        refined = []
        for k, kind in ext:
            lo_, hi_ = xs[max(k - 1, 0)], xs[min(k + 1, len(xs) - 1)]
            sign = -1.0 if kind == "max" else 1.0
            res = minimize_scalar(lambda lp: sign * _mass(eos, lp, refine_rtol), bounds=(lo_, hi_),
                                  method="bounded", options={"xatol": 1e-8})
            t = (float(res.x), float(sign * res.fun))
            (maxima if kind == "max" else minima).append(t)
            refined.append((t, kind))
        # stable (rising) branches inside this segment
        start = (float(xs[0]), float(ms[0])) if first == 1 else None
        for t, kind in refined:
            if kind == "min":
                start = t
            elif start is not None:
                specs.append((start[0], start[1], t[0], t[1], False))
                start = None
        if start is not None and last_dir == 1:
            specs.append((start[0], start[1], float(xs[-1]), float(ms[-1]), True))
    return maxima, minima, specs


def scan(eos, pc_min: float = 1.0, pc_max: float | None = None, n: int = 96, *, tol_m: float = 1e-3,
         min_dlnpc: float = 2e-3, tol_turn: float = 1e-4, eps_m: float = 1e-5, max_levels: int = 3,
         max_evals: int = 4000, rtol: float = 1e-7, refine_rtol: float = 1e-9,
         require_complete: bool = False) -> StellarSequence:
    """Convergence-aware census of stable branches (see module docstring). Units: MeV fm^-3, Msun.

    eps_m is the declared mass-noise floor: turning points whose prominence is below it are not resolved. The floor
    used is max(eps_m, 10 x measured noise), the noise being the largest |M(rtol) - M(rtol/100)| at five nodes
    (first attempt with 1e-6 found spurious micro-branches near the SLy4 maximum: noise there is ~1.6e-6 Msun at
    rtol=1e-7, 1.6e-7 at 1e-9 from table interpolation; kept in the post-audit record)."""
    from .diagnostics import diagnostic_reason
    if not (np.isfinite(pc_min) and pc_min > 0 and (pc_max is None or np.isfinite(pc_max))):
        raise ValueError(f"central pressures must be finite and positive in MeV fm^-3, got {pc_min} and {pc_max}")
    reasons: list[str] = []
    limited_by = None
    p_hi = min(eos.p_max, 4000.0)
    causal = getattr(eos, "p_causal_max", p_hi)
    if diagnostic_reason(eos) is None and causal < p_hi:
        p_hi, limited_by = causal * (1 - 1e-12), "causality"
    note = None
    if pc_max is not None:
        if pc_max > p_hi:
            note = f"pc_max {pc_max:.4g} clipped to {p_hi:.4g} ({limited_by or 'table end'})"
        else:
            p_hi, limited_by = pc_max, "pc_max"
    if not pc_min < p_hi:
        raise ValueError(f"pc_min = {pc_min:.4g} is not below the highest usable central pressure {p_hi:.4g} MeV fm^-3 "
                         f"({limited_by or 'table end'})")
    lo, hi = float(np.log(pc_min)), float(np.log(p_hi))
    sampler = _Sampler(eos, rtol)
    lps = np.unique(np.r_[np.linspace(lo, hi, n), _transition_seeds(eos, lo, hi)])
    noise = 0.0
    for lp in np.linspace(lo, hi, 7)[1:-1]:
        m_a = sampler(lp)
        try:
            m_b = _mass(eos, lp, rtol * 1e-2)
        except (RuntimeError, ValueError, FloatingPointError, ZeroDivisionError):
            continue
        if m_a is not None:
            noise = max(noise, abs(m_a - m_b))
    eps_m = max(eps_m, 10 * noise)
    prev, level = None, 0
    for level in range(max_levels + 1):
        x, mm = _census(sampler, lps, tol_m, min_dlnpc, max_evals, eps_m)
        maxima, minima, specs = _turning_points(eos, x, mm, refine_rtol, eps_m)
        census = (len(maxima), len(minima), sorted(m for _, m in maxima + minima))
        if prev is not None and census[0] == prev[0] and census[1] == prev[1] and np.allclose(
                census[2], prev[2], atol=tol_turn, rtol=0):
            break
        prev = census
        if sampler.n >= max_evals:
            reasons.append(f"evaluation budget {max_evals} exhausted at level {level}")
            break
        lps = 0.5 * (x[1:] + x[:-1])   # next level: every midpoint
    else:
        reasons.append(f"census changed at every one of {max_levels} refinement levels")
    fails = sorted(sampler.fail)
    if fails:
        reasons.append(f"{len(fails)} failed integration(s) in [{np.exp(lo):.4g}, {np.exp(hi):.4g}] MeV fm^-3 "
                       f"(first at P_c = {np.exp(fails[0]):.4g}); failed intervals are not bridged")
    keep = np.isfinite(mm)
    seq = StellarSequence(eos, x[keep], mm[keep], np.array([sampler.r[v] for v in x[keep]]), maxima, minima,
                          failures=[float(v) for v in fails])
    for lp0, m0, lp1, m1, open_end in specs:
        if m1 > m0:
            seq.branches.append(Branch(len(seq.branches), lp0, lp1, m0, m1, open_ended=open_end))
            if open_end:
                seq.open_endpoints.append((lp1, m1))     # v0.4: not a turning point, never in seq.maxima
                if lp1 < hi - 1e-12:
                    reasons.append(f"branch {len(seq.branches) - 1} ends at a failed integration, not a turning point")
    if any(b.open_ended for b in seq.branches) and limited_by is None:
        limited_by = "table end"
    if note:
        reasons.append(note)
    hard = [r for r in reasons if not r.startswith("pc_max")]
    seq.status = CensusStatus(not hard, reasons, sampler.n, level,
                              dict(n=n, tol_m=tol_m, min_dlnpc=min_dlnpc, tol_turn=tol_turn, eps_m=eps_m, mass_noise=noise, rtol=rtol,
                                   pc_range=[float(np.exp(lo)), float(np.exp(hi))]), limited_by)
    if require_complete:
        seq.require_complete()
    return seq

# Curated distribution API; generated without modifying kernels.
__all__ = ['AmbiguousMassError', 'IncompleteCensusError', 'OpenEndedSequenceError', 'Branch', 'CensusStatus', 'StellarSequence', 'scan']
__api_stability__ = {'AmbiguousMassError': 'provisional', 'IncompleteCensusError': 'provisional', 'OpenEndedSequenceError': 'provisional', 'Branch': 'provisional', 'CensusStatus': 'provisional', 'StellarSequence': 'provisional', 'scan': 'provisional'}
