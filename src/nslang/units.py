"""Dimension types for NSLang expressions (natural units hbar = c = k_B = 1 except where stated).

Base dimensions: energy E (MeV) and length L (fm). hbar*c = 197.327 MeV fm has dimension E L, so it carries the
conversion explicitly rather than hiding it. A dimension is an exponent vector (e, l) with rational entries.

The checker is a static type system over sympy expression trees (rules in SPEC.md section 3):
  * symbols and named constants have declared dimensions (the typing context Gamma);
  * numbers are dimensionless;
  * sums, comparisons and Piecewise branches need equal dimensions (a literal 0 takes its siblings' dimension);
  * products add exponents, powers scale them (the exponent must be a dimensionless number);
  * transcendental functions (exp, log, sinh, asinh, ...) need dimensionless arguments and return dimensionless;
  * d f / d x has dim(f) - dim(x).
It runs at model compile time, before any numerical evaluation, and fails closed on anything it cannot type.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

import sympy as sp
from sympy.core.function import AppliedUndef

from nsunits import HBARC_MEV_FM  # noqa: F401  (one definition, CODATA 2018; see contracts/C-UNITS.md)


@dataclass(frozen=True)
class Dim:
    e: Fraction = Fraction(0)
    l: Fraction = Fraction(0)

    def __mul__(self, o: "Dim") -> "Dim":
        return Dim(self.e + o.e, self.l + o.l)

    def __truediv__(self, o: "Dim") -> "Dim":
        return Dim(self.e - o.e, self.l - o.l)

    def __pow__(self, k) -> "Dim":
        k = Fraction(k)
        return Dim(self.e * k, self.l * k)

    @property
    def dimensionless(self) -> bool:
        return self.e == 0 and self.l == 0

    def __str__(self) -> str:
        if self.dimensionless:
            return "1"
        parts = [f"MeV^{self.e}" if self.e not in (0, 1) else ("MeV" if self.e == 1 else ""),
                 f"fm^{self.l}" if self.l not in (0, 1) else ("fm" if self.l == 1 else "")]
        return " ".join(p for p in parts if p)


ONE = Dim()
ENERGY = Dim(Fraction(1))                       # MeV: masses, chemical potentials, temperatures, momenta (x c)
LENGTH = Dim(Fraction(0), Fraction(1))          # fm
DENSITY = LENGTH ** -3                          # fm^-3
ENERGY_DENSITY = ENERGY * DENSITY               # MeV fm^-3: energy density, pressure
HBARC = ENERGY * LENGTH                         # MeV fm

NAMED = {"1": ONE, "MeV": ENERGY, "fm": LENGTH, "fm^-3": DENSITY, "MeV/fm^3": ENERGY_DENSITY,
         "MeV*fm": HBARC, "fm^-1": LENGTH ** -1, "fm^3": LENGTH ** 3, "MeV^-1": ENERGY ** -1,
         "MeV*fm^3": ENERGY * LENGTH ** 3, "MeV*fm^6": ENERGY * LENGTH ** 6}


def parse_dim(text: str) -> Dim:
    try:
        return NAMED[text.strip()]
    except KeyError as exc:
        raise DimensionError(f"unknown unit '{text}'; known: {sorted(NAMED)}") from exc


class DimensionError(TypeError):
    pass


_DIMENSIONLESS_FUNCS = (sp.exp, sp.log, sp.sin, sp.cos, sp.tanh, sp.sinh, sp.cosh, sp.asinh, sp.acosh,
                        sp.atanh, sp.atan, sp.erf)


def _is_literal_zero(expr: sp.Basic) -> bool:
    return bool(expr.is_Number and expr == 0)


def _common(dims_args: list[tuple[sp.Basic, Dim]], what: str, expr: sp.Basic) -> Dim:
    """Rule T-Zero: a literal numeric 0 takes whatever dimension its siblings have. Only a literal written as 0
    qualifies; an expression that merely simplifies to zero (x - x) is typed by its parts, so it cannot hide an error."""
    nonzero = [(a, d) for a, d in dims_args if not _is_literal_zero(a)]
    if not nonzero:
        return ONE
    first = nonzero[0][1]
    if any(d != first for _, d in nonzero):
        terms = ", ".join(f"{a} : {d}" for a, d in nonzero)
        raise DimensionError(f"{what} of unlike dimensions: {terms}")
    return first


def dim_of(expr: sp.Basic, ctx: dict[sp.Symbol, Dim]) -> Dim:
    """Infer the dimension of expr under the typing context ctx; raise DimensionError if it is ill-typed.

    Works on evaluated and on unevaluated trees (sympy evaluate=False); the compiler types the unevaluated parse
    tree first so that cancellations cannot hide dimension errors (SPEC.md section 3, rule T-Raw)."""
    if expr.is_Number or expr in (sp.pi, sp.E):
        return ONE
    if expr.is_Symbol:
        if expr not in ctx:
            raise DimensionError(f"untyped symbol {expr}")
        return ctx[expr]
    if isinstance(expr, AppliedUndef):          # a declared unknown function such as eps(n): typed by the context
        if expr not in ctx:
            raise DimensionError(f"untyped function {expr}")
        return ctx[expr]
    if expr.is_Add:
        return _common([(a, dim_of(a, ctx)) for a in expr.args], "sum", expr)
    if expr.is_Mul:
        out = ONE
        for a in expr.args:
            out = out * dim_of(a, ctx)
        return out
    if expr.is_Pow:
        base, ex = expr.args
        if not dim_of(ex, ctx).dimensionless:
            raise DimensionError(f"dimensionful exponent in {expr}")
        db = dim_of(base, ctx)
        if db.dimensionless:
            return ONE
        if not ex.is_Rational and not ex.free_symbols:
            ex = ex.doit()                      # unevaluated literal exponent such as Mul(1, Pow(3, -1))
        if not ex.is_Rational:
            raise DimensionError(f"non-rational power of a dimensionful base in {expr}")
        return db ** Fraction(int(ex.p), int(ex.q))
    if isinstance(expr, _DIMENSIONLESS_FUNCS):
        for a in expr.args:
            if not dim_of(a, ctx).dimensionless:
                raise DimensionError(f"{expr.func.__name__} of a dimensionful argument: {a} : {dim_of(a, ctx)}")
        return ONE
    if isinstance(expr, (sp.Max, sp.Min)) or isinstance(expr, sp.Abs):
        return _common([(a, dim_of(a, ctx)) for a in expr.args], expr.func.__name__, expr)
    if isinstance(expr, sp.Heaviside):
        dim_of(expr.args[0], ctx)               # the argument must be typable; a step of any dimension is 1
        return ONE
    if isinstance(expr, sp.Piecewise):
        pairs = []
        for val, cond in expr.args:
            pairs.append((val, dim_of(val, ctx)))
            if cond not in (sp.true, sp.false):
                _check_relation(cond, ctx)
        return _common(pairs, "Piecewise branches", expr)
    if isinstance(expr, sp.Derivative):
        d = dim_of(expr.expr, ctx)
        for v, k in expr.variable_count:
            d = d / dim_of(v, ctx) ** k
        return d
    raise DimensionError(f"no typing rule for {expr.func.__name__} in {expr}")


def _check_relation(rel: sp.Basic, ctx: dict[sp.Symbol, Dim]) -> None:
    if isinstance(rel, (sp.And, sp.Or)):
        for a in rel.args:
            _check_relation(a, ctx)
        return
    if isinstance(rel, sp.core.relational.Relational):
        a, b = dim_of(rel.lhs, ctx), dim_of(rel.rhs, ctx)
        if a != b and not (_is_literal_zero(rel.rhs) or _is_literal_zero(rel.lhs)):
            raise DimensionError(f"comparison of unlike dimensions: {rel}")
        return
    raise DimensionError(f"unsupported condition {rel}")

# Curated distribution API; generated without modifying kernels.
__all__ = ['Dim', 'DimensionError', 'dim_of', 'parse_dim', 'ONE', 'ENERGY', 'LENGTH', 'DENSITY', 'ENERGY_DENSITY', 'HBARC', 'HBARC_MEV_FM']
__api_stability__ = {'Dim': 'experimental', 'DimensionError': 'experimental', 'dim_of': 'experimental', 'parse_dim': 'experimental', 'ONE': 'experimental', 'ENERGY': 'experimental', 'LENGTH': 'experimental', 'DENSITY': 'experimental', 'ENERGY_DENSITY': 'experimental', 'HBARC': 'experimental', 'HBARC_MEV_FM': 'experimental'}
