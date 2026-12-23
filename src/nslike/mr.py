"""EOS-independent (M, R) likelihood from released posterior samples.

    log L(M, R) = log posterior_KDE(M, R) - log sampling_prior_nondata(M, R)   inside the released support,
                = -inf                                                       outside it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .guard import _SUP, _UNS, DepthErrorModel
from .kde import GridKDE2D

# v0.2 depth thresholds (2026-10-31). Their cited calibration test (tests/test_guard.py::test_nicer_depth_calibration)
# is not in the tree; a pointwise recalibration (nslike/validation/depth_calibration.py, 2026-11-01) finds relative
# errors of 0.12-0.18 nats at depth -1.5..-3 for n_eff 2e5 (larger at smaller n or bandwidth x2). v0.3 integrates
# with that pointwise model (``node_info``); these constants remain only for the legacy curve-level ``depth``.
DEPTH_VALID = -2.0
DEPTH_FLOOR = -8.0


@dataclass
class MRLikelihood:
    name: str
    m: np.ndarray
    r: np.ndarray
    weights: np.ndarray | None
    prior: object  # nslike.priors class with logpdf(m, r) and support(m, r)
    bw_scale: float = 1.0
    n_grid: int = 512
    kde: GridKDE2D = field(init=False, repr=False)

    def __post_init__(self) -> None:
        m, r = np.asarray(self.m, float), np.asarray(self.r, float)
        self.kde = GridKDE2D(np.c_[m, r], self.weights, bw_scale=self.bw_scale, n_grid=self.n_grid)

    def __call__(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        lp = self.prior.logpdf(m, r)
        out = np.full(m.shape, -np.inf)
        ok = np.isfinite(lp)
        if ok.any():
            out[ok] = self.kde.logpdf(np.c_[m[ok], r[ok]]) - lp[ok]
        return out

    def depth(self, m: np.ndarray, r: np.ndarray) -> float:
        """Max over the points of the posterior KDE log density minus its peak (0 at the peak, very negative far out)."""
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        if m.size == 0:
            return -np.inf
        return float(np.max(self.kde.logpdf(np.c_[m.ravel(), r.ravel()])) - self.kde.log_peak)

    depth_valid = DEPTH_VALID
    depth_floor = DEPTH_FLOOR

    @property
    def error_model(self) -> DepthErrorModel:
        """Pointwise error model for this estimator's n_eff and bandwidth (raises if uncalibrated)."""
        return DepthErrorModel.for_estimator(self.kde.n_eff, self.bw_scale)

    def node_info(self, m: np.ndarray, r: np.ndarray):
        """Per-node (log L, depth, class, log envelope L, assumptions, error model, depth_valid) for nslike.guard.

        Nodes outside the released analysis-prior support carry no information (class unsupported, never zero).
        """
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        model = self.error_model
        lp = self.prior.logpdf(m, r)
        inside = np.isfinite(lp)
        kd = self.kde.logpdf(np.c_[m.ravel(), r.ravel()]).reshape(m.shape)
        depth = kd - self.kde.log_peak
        ll = np.where(inside, kd - np.where(inside, lp, 0.0), -np.inf)
        cls = np.where(inside & (depth >= model.depth_supported), _SUP, _UNS)
        env = np.full(m.shape, -np.inf)
        uns = cls == _UNS
        if uns.any():
            env[uns] = (self.kde.log_density_envelope(np.c_[m[uns], r[uns]])
                        - self.prior.log_density_formula(m[uns], r[uns]))
        why = (f"prior {type(self.prior).__name__} continued outside support for A-ENV",)
        return ll, depth, cls, env, why, model, self.depth_valid

    def quantiles(self, q: tuple[float, ...] = (0.16, 0.5, 0.84)) -> dict[str, list[float]]:
        w = np.ones(len(self.m)) if self.weights is None else np.asarray(self.weights, float)
        out = {}
        for name, x in (("M", np.asarray(self.m)), ("R", np.asarray(self.r))):
            i = np.argsort(x)
            c = np.cumsum(w[i]) / w.sum()
            out[name] = [float(np.interp(qq, c, x[i])) for qq in q]
        return out

# Curated distribution API; generated without modifying kernels.
__all__ = ['MRLikelihood']
__api_stability__ = {'MRLikelihood': 'experimental'}
