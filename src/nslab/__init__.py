"""Laboratory constraints as likelihood objects, so laboratory and astrophysical data enter one inference.

* HypernuclearSet: Lambda single-particle binding energies (Gal, Hungerford & Millener 2016, Table IV; transcribed by
  the hyperon-onset-02 study) with an explicit covariance: per-state errors plus fully correlated offsets per reaction
  class (piK, eeK, ...). Offset sizes must be supplied by the analysis (none are shipped as defaults).
* GaussianConstraint: a published measurement treated as a Gaussian likelihood (PREX-II, CREX skins are provided).
* BandConstraint: a published band with soft (error-function) edges. Band values must be entered from the source
  table; none are shipped, to avoid transcription from memory.
A model supplies the prediction (e.g. a skin thickness from a functional); mapping model -> observable is the caller's.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import log_ndtr

from nsframework.resources import tables


def _finite(value, name):
    arr = np.asarray(value, float)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return arr


def _positive_scalar(value, name):
    arr = _finite(value, name)
    if arr.ndim or isinstance(value, (bool, np.bool_)) or arr <= 0:
        raise ValueError(f"{name} must be a positive finite scalar")


@dataclass
class HypernuclearSet:
    label: np.ndarray
    a: np.ndarray
    l: np.ndarray
    b: np.ndarray
    sigma: np.ndarray
    reaction: np.ndarray

    def __post_init__(self):
        arrays = [np.asarray(getattr(self, key)) for key in ("label", "a", "l", "b", "sigma", "reaction")]
        if any(a.ndim != 1 or a.shape != arrays[0].shape for a in arrays) or not arrays[0].size:
            raise ValueError("hypernuclear columns must be nonempty vectors of identical shape")
        self.b = _finite(self.b, "binding energies")
        self.sigma = _finite(self.sigma, "sigma")
        self.reaction = np.asarray(self.reaction)
        if np.any(self.sigma <= 0):
            raise ValueError("sigma must be positive")

    def covariance(self, class_offsets: dict[str, float] | None = None) -> np.ndarray:
        self.__post_init__()
        cov = np.diag(self.sigma**2)
        for cls, s in (class_offsets or {}).items():
            if cls not in self.reaction:
                raise ValueError(f"unknown reaction class {cls!r}")
            if isinstance(s, (bool, np.bool_)) or np.ndim(s) or not np.isfinite(s) or s < 0:
                raise ValueError("class offset uncertainty must be finite and nonnegative")
            m = (self.reaction == cls).astype(float)
            cov += s * s * np.outer(m, m)
        _finite(cov, "covariance (uncertainty scale overflow)")
        return cov

    def chi2(self, prediction: np.ndarray, class_offsets: dict[str, float] | None = None) -> float:
        prediction = _finite(prediction, "prediction")
        if prediction.shape != self.b.shape:
            raise ValueError("one prediction per hypernuclear datum required")
        r = prediction - self.b
        try:
            result = float(r @ np.linalg.solve(self.covariance(class_offsets), r))
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance must be numerically positive definite") from exc
        _finite(result, "chi2 (prediction/uncertainty scale overflow)")
        return result


def load_hypernuclear(path: Path | None = None) -> HypernuclearSet:
    path = path or tables() / "hypernuclear_BLambda_GHM2016.csv"
    rows = [ln.split(",") for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    col = lambda i: np.array([r[i] for r in rows])
    return HypernuclearSet(col(0), col(1).astype(int), col(7).astype(int), col(8).astype(float), col(9).astype(float),
                           col(6))


@dataclass(frozen=True)
class GaussianConstraint:
    name: str
    value: float
    sigma: float
    unit: str
    source: str

    def __post_init__(self):
        if _finite(self.value, "measurement value").ndim:
            raise ValueError("measurement value must be a scalar")
        _positive_scalar(self.sigma, "sigma")

    def loglike(self, x: float) -> float:
        if _finite(x, "prediction").ndim:
            raise ValueError("prediction must be a scalar")
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                result = float(-0.5 * ((np.float64(x) - self.value) / self.sigma) ** 2
                               - 0.5*np.log(2*np.pi) - np.log(self.sigma))
        except FloatingPointError as exc:
            raise ValueError("Gaussian prediction/uncertainty exceeds numerical range") from exc
        _finite(result, "Gaussian log likelihood")
        return result


@dataclass(frozen=True)
class BandConstraint:
    """Band lo(x) <= f(x) <= hi(x) at points x, each edge softened by a Gaussian of width softness*(hi - lo).

    Post-audit F15 (2026-11-01): points of one published band are *correlated* (one analysis, one envelope), not
    independent observations. v0.2 summed the per-point terms, so sampling the same band more densely made it more
    constraining. v0.3 averages the per-point terms and multiplies by ``n_independent`` (default 1: the band counts as
    one constraint). A larger value must come from the source's own covariance or correlation length, with a
    citation; it is not a free knob. The band is a soft-edged envelope, not a posterior with a covariance."""
    name: str
    x: tuple
    lo: tuple
    hi: tuple
    unit: str
    source: str
    softness: float = 0.1
    n_independent: int = 1

    def __post_init__(self):
        x, lo, hi = [_finite(a, "band columns") for a in (self.x, self.lo, self.hi)]
        if x.ndim != 1 or not x.size or lo.shape != x.shape or hi.shape != x.shape:
            raise ValueError("band columns must be nonempty vectors of identical shape")
        if np.any(np.diff(x) <= 0) or np.any(hi <= lo):
            raise ValueError("band grid must increase and upper bounds must exceed lower bounds")
        width = _finite(hi-lo, "band width")
        _positive_scalar(self.softness, "softness")
        softened = _finite(self.softness*width, "softened band width")
        if np.any(softened <= 0):
            raise ValueError("softened band width must be numerically positive")
        if (isinstance(self.n_independent, (bool, np.bool_)) or not isinstance(self.n_independent, (int, np.integer))
                or not 1 <= self.n_independent <= len(x)):
            raise ValueError("n_independent must be an integer between 1 and the number of band points")

    def loglike(self, f_values: np.ndarray) -> float:
        _finite(f_values, "prediction")
        f, lo, hi = np.asarray(f_values, float), np.asarray(self.lo), np.asarray(self.hi)
        if f.shape != lo.shape:
            raise ValueError("one prediction per band point")
        if self.n_independent < 1 or self.n_independent > len(lo):
            raise ValueError("n_independent must be between 1 and the number of band points")
        w = self.softness * (hi - lo)
        terms = log_ndtr((f - lo) / w) + log_ndtr((hi - f) / w)
        result = float(self.n_independent * np.mean(terms))
        _finite(result, "band log likelihood (prediction/softness exceeds numerical range)")
        return result


PREX2_RSKIN_PB208 = GaussianConstraint("neutron skin 208Pb", 0.283, 0.071, "fm",
                                       "PREX-II: Adhikari et al. 2021, PRL 126, 172502")
CREX_RSKIN_CA48 = GaussianConstraint("neutron skin 48Ca", 0.121, float(np.hypot(0.026, 0.024)), "fm",
                                     "CREX: Adhikari et al. 2022, PRL 129, 042501 (exp and model errors combined)")

# Curated distribution API; generated without modifying kernels.
__all__ = ['HypernuclearSet', 'load_hypernuclear', 'GaussianConstraint', 'BandConstraint', 'PREX2_RSKIN_PB208', 'CREX_RSKIN_CA48']
__api_stability__ = {'HypernuclearSet': 'experimental', 'load_hypernuclear': 'experimental', 'GaussianConstraint': 'experimental', 'BandConstraint': 'experimental', 'PREX2_RSKIN_PB208': 'experimental', 'CREX_RSKIN_CA48': 'experimental'}
