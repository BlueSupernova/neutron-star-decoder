"""Marginal likelihood of an EOS curve for one isolated-star (M, R) likelihood.

    L(EOS) = integral dM  pi(M | EOS)  sum_b  w_b(M) L_data(M, R_b(M))

Branches b are stable segments of the EOS sequence (the caller decides which branches are physically allowed, e.g.
rapid- or slow-conversion stability). w_b(M) is an explicitly normalized *branch-population prior*: the probability
that a star of mass M sits on branch b, with sum_b w_b(M) = 1 wherever at least one branch has weight at M
(``BranchPrior``). The default ``equal`` reproduces the v0.1-v0.2 convention (twins share the mass prior equally).
Which branch real stars occupy depends on formation and conversion physics that is NOT known; results with twins
must be reported under more than one branch prior (``branch_prior_sensitivity``).

The mass population is flat on [m_lo, M_max(EOS)], normalized per EOS (Occam factor) or unnormalized; with
``normalize='realized'`` the flat density is normalized over the masses the EOS actually realizes (differs from the
v0.2 interval normalization only when some masses in [m_lo, M_max] have no stable star of nonzero branch weight).

v0.3 (2026-11-01, post-audit F02): every quadrature node is classified (``nslike.guard``) and the result carries an
integrated lower/upper bound and unsupported share instead of a status from the curve's maximum depth alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from scipy.special import logsumexp

from .guard import _SUP, _UNS, _ZERO, CERT_EXACT, DepthErrorModel, LikelihoodEval, apply_policy, integrate


@dataclass(frozen=True)
class Branch:
    """One stable branch, masses increasing [Msun]; radii [km]."""
    m: np.ndarray
    r: np.ndarray

    def __post_init__(self) -> None:
        if len(self.m) < 2 or np.any(np.diff(self.m) <= 0):
            raise ValueError("branch masses must be strictly increasing with >= 2 points")
        if len(self.r) != len(self.m) or not (np.isfinite(self.m).all() and np.isfinite(self.r).all()):
            raise ValueError("branch m and r must be finite arrays of equal length")


@dataclass(frozen=True)
class BranchPrior:
    """Branch-population prior w_b(M), normalized over the branches that contain M.

    kind='equal': every branch containing M has the same weight (v0.1-v0.2 convention).
    kind='weights': fixed relative occupation ``weights[b]`` >= 0 per branch index (e.g. (1, 0) = only the first
    family is populated; (0.7, 0.3)); at each M the weights of the containing branches are renormalized to sum to 1.
    A mass where every containing branch has weight 0 is not realized by the population.
    These are *declared assumptions* about formation/conversion physics, not measurements.
    """
    kind: str = "equal"
    weights: tuple = ()
    label: str = ""

    def __post_init__(self) -> None:
        if self.kind not in ("equal", "weights"):
            raise ValueError(f"unknown branch prior {self.kind!r}")
        if self.kind == "weights":
            w = np.asarray(self.weights, float)
            if w.ndim != 1 or len(w) == 0 or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
                raise ValueError("branch weights must be finite, non-negative, not all zero")

    def matrix(self, covers: np.ndarray) -> np.ndarray:
        """covers: bool (n_branches, n_nodes) -> W (n_branches, n_nodes), columns summing to 1 or 0."""
        cov = np.asarray(covers, bool)
        if self.kind == "equal":
            raw = cov.astype(float)
        else:
            if len(self.weights) != cov.shape[0]:
                raise ValueError(f"{len(self.weights)} branch weights for {cov.shape[0]} branches")
            raw = cov * np.asarray(self.weights, float)[:, None]
        tot = raw.sum(axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(tot > 0, raw / np.where(tot > 0, tot, 1.0), 0.0)

    def describe(self) -> str:
        return self.label or (self.kind if self.kind == "equal" else f"weights{tuple(self.weights)}")


@dataclass(frozen=True)
class MassPopulation:
    m_lo: float = 1.0
    occam: bool = True
    dm: float = 0.002
    normalize: str = "interval"   # 'interval' (v0.2: 1/(M_max - m_lo)) or 'realized'

    def __post_init__(self) -> None:
        if self.normalize not in ("interval", "realized"):
            raise ValueError(self.normalize)

    def grid(self, m_max: float) -> np.ndarray:
        """Grid that ends exactly at m_max (trapezoid weights computed from its spacing)."""
        n = int(np.ceil((m_max - self.m_lo) / self.dm)) + 1
        return np.linspace(self.m_lo, m_max, max(n, 2))

    def log_density(self, m_max: float, realized_length: float | None = None) -> float:
        if not self.occam:
            return 0.0
        if self.normalize == "realized":
            if realized_length is None or realized_length <= 0:
                return -np.inf
            return -np.log(realized_length)
        return -np.log(m_max - self.m_lo)


def _trap_log_weights(x: np.ndarray) -> np.ndarray:
    w = np.empty_like(x)
    dx = np.diff(x)
    w[0], w[-1] = 0.5 * dx[0], 0.5 * dx[-1]
    w[1:-1] = 0.5 * (dx[:-1] + dx[1:])
    return np.log(w)


def node_info(loglike, m: np.ndarray, r: np.ndarray):
    """(log L, depth, node_class, log envelope L, assumptions, model, depth_valid) for any likelihood object.

    * objects with ``node_info`` (MRLikelihood) supply everything;
    * objects with ``depth`` / ``depth_valid`` / ``depth_floor`` only (e.g. exact test posteriors) get pointwise
      depths from single-point ``depth`` calls and the coarse ``DepthErrorModel.generic``;
    * plain callables are exact likelihoods: every finite node is supported with zero estimator error.
    """
    if hasattr(loglike, "node_info"):
        return loglike.node_info(m, r)
    ll = np.asarray(loglike(m, r), float)
    if hasattr(loglike, "depth"):
        d = np.array([loglike.depth(np.array([a]), np.array([b])) for a, b in zip(m, r)], float)
        dv, df = float(loglike.depth_valid), float(loglike.depth_floor)
        model = DepthErrorModel.generic(dv, df)
        cls = np.where(d >= model.depth_supported, _SUP, _UNS)
        log_peak = ll - d
        env = np.where(np.isfinite(log_peak), log_peak + model.envelope_depth, np.inf)
        return ll, d, cls, env, ("generic depth model",), model, dv
    cls = np.where(np.isneginf(ll), _ZERO, _SUP)
    return ll, np.full(ll.shape, np.nan), cls, np.full(ll.shape, -np.inf), ("exact likelihood",), \
        DepthErrorModel.generic(-np.inf, -np.inf), -np.inf


def log_marginal(branches: Sequence[Branch], loglike: Callable[[np.ndarray, np.ndarray], np.ndarray],
                 population: MassPopulation = MassPopulation(), return_diagnostics: bool = False,
                 on_floor: str = "raise", branch_prior: BranchPrior = BranchPrior(),
                 max_unsupported_share: float = 0.01, support_assumption: str = "envelope"):
    """log L(EOS); -inf if no stable star above m_lo (an exact zero, status 'valid').

    ``return_diagnostics=True`` returns a ``LikelihoodEval`` with the integrated bounds and never raises. Otherwise
    ``on_floor='raise'`` (default) raises ``TailLikelihoodError`` when unsupported nodes could carry more than
    ``max_unsupported_share`` of the likelihood.
    """
    zero = LikelihoodEval(-np.inf, -np.inf, "valid", -np.inf, -np.inf, 0.0, 0.0, ("exact zero: no stable star",),
                          certification=CERT_EXACT)
    if not branches:
        return zero if return_diagnostics else -np.inf
    m_max = max(float(b.m.max()) for b in branches)
    if m_max <= population.m_lo:
        return zero if return_diagnostics else -np.inf
    mg = population.grid(m_max)
    nb = len(branches)
    covers = np.array([(mg >= b.m.min()) & (mg <= b.m.max()) for b in branches])
    w = branch_prior.matrix(covers)
    realized = w.sum(axis=0) > 0
    lw_q = _trap_log_weights(mg)
    realized_len = float(np.exp(logsumexp(lw_q[realized]))) if realized.any() else 0.0
    log_pop = population.log_density(m_max, realized_len)
    shape = (nb, mg.size)
    t = np.full(shape, -np.inf)
    d = np.full(shape, np.nan)
    cls = np.full(shape, _ZERO)
    env = np.full(shape, -np.inf)
    assumptions, model, dv = (), None, -np.inf
    for i, b in enumerate(branches):
        use = w[i] > 0
        if not use.any():
            continue
        m_i = mg[use]
        r_i = np.interp(m_i, b.m, b.r)
        ll, dd, cc, ee, assumptions, model, dv = node_info(loglike, m_i, r_i)
        base = np.log(w[i, use]) + lw_q[use] + log_pop
        t[i, use] = ll + base
        d[i, use], cls[i, use], env[i, use] = dd, cc, ee + base
    if model is None or not np.isfinite(log_pop):
        return zero if return_diagnostics else -np.inf
    ev = integrate(t, d, cls, env, model, dv, max_unsupported_share=max_unsupported_share,
                   support_assumption=support_assumption,
                   assumptions=tuple(assumptions) + (f"branch prior: {branch_prior.describe()}",
                                                     f"mass population: flat, normalize={population.normalize}"))
    ev.detail.update(uncovered_mass_fraction=float(1 - realized_len / (m_max - population.m_lo)), n_branches=nb)
    if return_diagnostics:
        return ev
    return apply_policy(ev, on_floor)


def branch_prior_sensitivity(branches: Sequence[Branch], loglike, priors: Sequence[BranchPrior],
                             population: MassPopulation = MassPopulation()) -> dict:
    """Evaluate the same curve under several branch-population priors (report the spread with any twin result)."""
    return {p.describe(): log_marginal(branches, loglike, population, return_diagnostics=True, branch_prior=p)
            for p in priors}

# Curated distribution API; generated without modifying kernels.
__all__ = ['Branch', 'BranchPrior', 'MassPopulation', 'log_marginal']
__api_stability__ = {'Branch': 'experimental', 'BranchPrior': 'experimental', 'MassPopulation': 'experimental', 'log_marginal': 'experimental'}
