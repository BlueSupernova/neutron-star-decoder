"""Derivation, limit and dimension checks — the program's most frequent error class is a factor, sign or unit slip
(fm->cm 100x, a universal prefactor reused at another mass, a Q_sym sign, a printed factor-4 omission).

* `energy_from_pressure` / `first_law_mismatch`: symbolic T = 0 thermodynamics, eps = mu dp/dmu - p.
* `check_limit`: symbolic limit of an expression.
* `Dim`: a tiny dimension algebra (M, L, T, Theta) for quick dimensional checks without extra dependencies.
* `first_law_residual`: numerical eps + P - mu n check for tables.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import sympy as sp


def energy_from_pressure(p_expr: sp.Expr, mu: sp.Symbol) -> sp.Expr:
    """Zero-temperature energy density implied by a grand-canonical pressure p(mu)."""
    return sp.simplify(mu * sp.diff(p_expr, mu) - p_expr)


def first_law_mismatch(p_expr: sp.Expr, eps_claimed: sp.Expr, mu: sp.Symbol) -> sp.Expr:
    """Simplified difference between a claimed eps(mu) and the first-law value (0 if consistent)."""
    return sp.simplify(energy_from_pressure(p_expr, mu) - eps_claimed)


def check_limit(expr: sp.Expr, var: sp.Symbol, point, expected, direction: str = "+") -> bool:
    return bool(sp.simplify(sp.limit(expr, var, point, dir=direction) - expected) == 0)


def first_law_residual(n: np.ndarray, p: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """(eps + P - mu n)/eps with mu = d eps/d n by finite differences on the given grid."""
    mu = np.gradient(eps, n)
    return (eps + p - mu * n) / eps


@dataclass(frozen=True)
class Dim:
    """Exponents of mass, length, time, temperature."""
    m: float = 0.0
    l: float = 0.0
    t: float = 0.0
    k: float = 0.0

    def __mul__(self, o: "Dim") -> "Dim":
        return Dim(self.m + o.m, self.l + o.l, self.t + o.t, self.k + o.k)

    def __truediv__(self, o: "Dim") -> "Dim":
        return Dim(self.m - o.m, self.l - o.l, self.t - o.t, self.k - o.k)

    def __pow__(self, e: float) -> "Dim":
        return Dim(self.m * e, self.l * e, self.t * e, self.k * e)

    @property
    def dimensionless(self) -> bool:
        return self == Dim()


MASS, LENGTH, TIME, TEMP = Dim(m=1), Dim(l=1), Dim(t=1), Dim(k=1)
VELOCITY = LENGTH / TIME
ENERGY = MASS * VELOCITY**2
PRESSURE = ENERGY / LENGTH**3
GRAV_CONST = LENGTH**3 / (MASS * TIME**2)
EMISSIVITY = ENERGY / (LENGTH**3 * TIME)

# Curated distribution API; generated without modifying kernels.
__all__ = ['energy_from_pressure', 'first_law_mismatch', 'check_limit', 'first_law_residual', 'Dim', 'VELOCITY', 'ENERGY', 'PRESSURE', 'GRAV_CONST', 'EMISSIVITY']
__api_stability__ = {'energy_from_pressure': 'stable', 'first_law_mismatch': 'stable', 'check_limit': 'stable', 'first_law_residual': 'stable', 'Dim': 'stable', 'VELOCITY': 'stable', 'ENERGY': 'stable', 'PRESSURE': 'stable', 'GRAV_CONST': 'stable', 'EMISSIVITY': 'stable'}
