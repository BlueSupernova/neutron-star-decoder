"""Injection–recovery harness: synthetic posteriors with a known likelihood and a known sampling prior.

A synthetic 'analysis' has likelihood L(M, R) = N(M; mu_m, s_m) N(R; mu_r, s_r) with correlation rho and a
declared sampling prior. Posterior samples are drawn by importance resampling from a broad proposal.
The reconstructed likelihood must reproduce exact log-ratios between EOS curves.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .eos_marginal import Branch, MassPopulation, log_marginal


@dataclass(frozen=True)
class SyntheticAnalysis:
    mu_m: float = 1.45
    s_m: float = 0.07
    mu_r: float = 11.8
    s_r: float = 0.9
    rho: float = 0.3

    def loglike(self, m: np.ndarray, r: np.ndarray) -> np.ndarray:
        a = (np.asarray(m) - self.mu_m) / self.s_m
        b = (np.asarray(r) - self.mu_r) / self.s_r
        q = (a * a - 2 * self.rho * a * b + b * b) / (1 - self.rho**2)
        return -0.5 * q - np.log(2 * np.pi * self.s_m * self.s_r * np.sqrt(1 - self.rho**2))


def draw_posterior(analysis: SyntheticAnalysis, prior, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Posterior samples proportional to L * prior via importance resampling from a wide uniform box."""
    rng = np.random.default_rng(seed)
    big = 40 * n
    m = rng.uniform(analysis.mu_m - 6 * analysis.s_m, analysis.mu_m + 6 * analysis.s_m, big)
    r = rng.uniform(analysis.mu_r - 6 * analysis.s_r, analysis.mu_r + 6 * analysis.s_r, big)
    lw = analysis.loglike(m, r) + prior.logpdf(m, r)
    ok = np.isfinite(lw)
    m, r, lw = m[ok], r[ok], lw[ok]
    p = np.exp(lw - lw.max())
    idx = rng.choice(len(m), size=n, replace=True, p=p / p.sum())
    return m[idx], r[idx]


def straight_curve(r_at_14: float, slope: float = -0.6, m_max: float = 2.2) -> list[Branch]:
    """A simple monotone M-R relation R(M) = r_at_14 + slope (M - 1.4) on [0.9, m_max]."""
    m = np.linspace(0.9, m_max, 200)
    return [Branch(m, r_at_14 + slope * (m - 1.4))]


def exact_log_ratio(analysis: SyntheticAnalysis, curve_a: list[Branch], curve_b: list[Branch],
                    population: MassPopulation = MassPopulation()) -> float:
    return log_marginal(curve_a, analysis.loglike, population) - log_marginal(curve_b, analysis.loglike, population)

# Curated distribution API; generated without modifying kernels.
__all__ = ['SyntheticAnalysis', 'draw_posterior', 'straight_curve', 'exact_log_ratio']
__api_stability__ = {'SyntheticAnalysis': 'experimental', 'draw_posterior': 'experimental', 'straight_curve': 'experimental', 'exact_log_ratio': 'experimental'}
