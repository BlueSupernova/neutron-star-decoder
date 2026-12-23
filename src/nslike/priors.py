"""Sampling priors of released NICER analyses, in (M [Msun], R [km]).

Only the *non-data* part is divided out. Radio-timing mass priors are measurements of the same star and stay
in the likelihood (the supplementary audit's rule; dividing them out was a documented failure).
Each prior returns an unnormalized log density and a support mask; constants are irrelevant for ratios.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GM_SUN_KM = 1.4766250614  # G Msun / c^2 in km


def log_g_cgs(m: np.ndarray, r: np.ndarray) -> np.ndarray:
    """log10 of non-rotating surface gravity GM / (R^2 sqrt(1 - 2GM/Rc^2)) in cm s^-2."""
    gm_cgs = 1.32712440018e26 * m  # cm^3 s^-2
    r_cm = r * 1e5
    x = 2 * GM_SUN_KM * m / r
    with np.errstate(invalid="ignore"):
        return np.log10(gm_cgs / (r_cm**2 * np.sqrt(1 - x)))


@dataclass(frozen=True)
class FlatMR:
    """X-PSI-style: flat in (M, R) inside the support (radio mass prior kept as data).

    Support: R <= r_max, R/r_g(M) > compactness_min, log g in [log_g_lo, log_g_hi], M in [m_lo, m_hi].
    Verified 2026-10-31 against Riley et al. 2021 (arXiv:2105.06980, Sec. 2.2.1 and Table: "joint prior PDF of mass
    and radius that is flat within the prior support", R_eq ~ U(3 r_g(1), 16 km), R_polar/r_g(M) > 3,
    13.7 <= log10 g_eff <= 15). Approximation kept: the compactness cut uses R_eq instead of R_polar and log g uses the
    non-rotating formula; both only move the support edge, far from the posterior bulk of the registered products.
    """
    r_max: float = 16.0
    r_min: float = 0.0   # Mauviard et al. 2025 (J0614) use U(6, 16) km; X-PSI J0740/J0437 use U(3 r_g(1 Msun), 16)
    compactness_min: float = 3.0
    log_g_lo: float = 13.7
    log_g_hi: float = 15.0
    m_lo: float = 1.0
    m_hi: float = 3.0
    note: str = "flat in (M, R) within support"

    def support(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        lg = log_g_cgs(m, r)
        return ((r <= self.r_max) & (r >= self.r_min) & (r / (GM_SUN_KM * m) > self.compactness_min) & (lg >= self.log_g_lo)
                & (lg <= self.log_g_hi) & (m >= self.m_lo) & (m <= self.m_hi))

    def logpdf(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        return np.where(self.support(m, r), 0.0, -np.inf)

    def log_density_formula(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        """The density formula continued outside the support (used only for the A-ENV envelope, v0.3)."""
        return np.zeros(np.broadcast(np.asarray(m), np.asarray(r)).shape)


@dataclass(frozen=True)
class UniformInverseCompactness:
    """Illinois–Maryland: c^2 R / GM ~ U(lo, hi) given M; radio mass prior kept as data.

    p(R | M) = 1 / ((hi - lo) GM/c^2), so the non-data density is proportional to 1/M.
    """
    lo: float = 3.2
    hi: float = 8.0
    note: str = "uniform in c^2 R/GM; density proportional to 1/M"

    def support(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        s = r / (GM_SUN_KM * m)
        return (s >= self.lo) & (s <= self.hi)

    def logpdf(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        return np.where(self.support(m, r), -np.log(m), -np.inf)

    def log_density_formula(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        return -np.log(m)


@dataclass(frozen=True)
class UniformCompactnessUniformMass:
    """Illinois–Maryland J0030 (2019): GM/Rc^2 ~ U(c_lo, c_hi), M ~ U(m_lo, m_hi): density proportional to M/R^2."""
    c_lo: float = 0.125
    c_hi: float = 0.3125
    m_lo: float = 1.0
    m_hi: float = 2.4
    note: str = "uniform compactness and uniform mass; density proportional to M/R^2"

    def support(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        c = GM_SUN_KM * m / r
        return (c >= self.c_lo) & (c <= self.c_hi) & (m >= self.m_lo) & (m <= self.m_hi)

    def logpdf(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        return np.where(self.support(m, r), np.log(m) - 2 * np.log(r), -np.inf)

    def log_density_formula(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        m, r = np.broadcast_arrays(np.asarray(m, float), np.asarray(r, float))
        return np.log(m) - 2 * np.log(r)

# Curated distribution API; generated without modifying kernels.
__all__ = ['FlatMR', 'UniformCompactnessUniformMass', 'UniformInverseCompactness']
__api_stability__ = {'FlatMR': 'experimental', 'UniformCompactnessUniformMass': 'experimental', 'UniformInverseCompactness': 'experimental'}
