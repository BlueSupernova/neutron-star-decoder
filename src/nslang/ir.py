"""NSLang model layer: a small declarative grammar compiled to a typed intermediate representation (IR).

Grammar (one statement per line, '#' starts a comment; formal version in SPEC.md section 2):
    model NAME
    network NAME                         # a network from reactions.yaml; fixes species and charges
    absent SPECIES [SPECIES ...]         # optional, right after network: species held at zero density; every
                                         # reaction involving them is removed before any check
    param NAME = NUMBER UNIT             # UNIT from units.NAMED, e.g. MeV, fm, MeV*fm, MeV/fm^3
    define NAME : UNIT = EXPR            # helper; EXPR may use params, earlier defines and densities n_<species>
    energy EXPR                          # total energy density including rest mass; must type to MeV/fm^3
    assert complete                      # v0.1 checks only this; other asserts are refused, not ignored

Compilation checks, in order, and stops at the first failure (fail closed):
  0. names: a param or define may not reuse a density name, a built-in (hbarc, pi, sqrt, ...), a sympy constant
     or a Python keyword, and nothing may be declared twice; model, network and energy appear at most once;
  1. every symbol is declared (densities n_<species> have type fm^-3; hbarc and pi are built in);
  2. every define types to its declared unit, and the energy types to MeV/fm^3 (units.dim_of). The unevaluated parse
     tree is typed first (rule T-Raw), then the simplified one, so n - n or x/x cannot hide a dimension error;
  3. every material species must enter the energy: a density absent from eps has mu = 0 identically, which would let
     that particle appear for free in equilibrium. Such a model is refused unless the species is declared 'absent'
     (rule T-Species);
  4. derived quantities are typed automatically: mu_i = d eps / d n_i must be MeV, P = sum mu_i n_i - eps must be
     MeV/fm^3. A model whose energy is dimensionally right but whose derivatives are not cannot pass;
  5. the network's reactions conserve charges, and 'assert complete' requires every composition direction to relax.
Equilibrium: with a complete network, beta and strangeness equilibrium are S^T mu = 0 (one equation per independent
reaction), equivalently mu in the row space of the conserved-charge matrix; equilibrium_conditions() returns them.
"""
from __future__ import annotations

import ast
import keyword
import math
import re
from dataclasses import dataclass, field

import sympy as sp
from sympy.parsing.sympy_parser import TokenError

from .reactions import Network, load
from .units import (DENSITY, ENERGY, ENERGY_DENSITY, HBARC, HBARC_MEV_FM, Dim, DimensionError, dim_of,
                   parse_dim)

SUPPORTED_ASSERTS = {"complete"}
MAX_EXPR_CHARS = 10_000
FUNCTIONS = {"sqrt": sp.sqrt, "exp": sp.exp, "log": sp.log, "asinh": sp.asinh, "Max": sp.Max, "Min": sp.Min}
RESERVED = {"hbarc", "pi", *FUNCTIONS, "E", "I", "oo", "zoo", "nan", "true", "false"}


def density_symbol(species: str) -> sp.Symbol:
    return sp.Symbol("n_" + species.replace("-", "m").replace("+", "p"), nonnegative=True)


@dataclass
class TypedModel:
    name: str
    network: Network
    params: dict[sp.Symbol, tuple[float, Dim]] = field(default_factory=dict)
    defines: dict[sp.Symbol, tuple[sp.Expr, Dim]] = field(default_factory=dict)
    energy: sp.Expr | None = None
    asserts: list[str] = field(default_factory=list)
    absent: set[str] = field(default_factory=set)
    ctx: dict[sp.Symbol, Dim] = field(default_factory=dict)

    @property
    def densities(self) -> dict[str, sp.Symbol]:
        return {s: density_symbol(s) for s in self.network.material}

    def expanded_energy(self) -> sp.Expr:
        e = self.energy
        for sym, (expr, _) in reversed(list(self.defines.items())):
            e = e.subs(sym, expr)
        return e

    def chemical_potentials(self) -> dict[str, sp.Expr]:
        e = self.expanded_energy()
        return {s: sp.diff(e, n) for s, n in self.densities.items()}

    def pressure(self) -> sp.Expr:
        mu = self.chemical_potentials()
        return sum(mu[s] * n for s, n in self.densities.items()) - self.expanded_energy()

    def equilibrium_conditions(self) -> list[sp.Expr]:
        """One condition sum_i nu_ij mu_i = 0 per independent reaction j (escaping neutrinos have mu = 0)."""
        mu = self.chemical_potentials()
        S, mat = self.network.stoich(), self.network.material
        chosen: list[int] = []
        for j in range(S.shape[1]):
            if sp.Matrix.hstack(*[S.col(k) for k in chosen + [j]]).rank() > len(chosen):
                chosen.append(j)
        return [sum(S[i, j] * mu[s] for i, s in enumerate(mat)) for j in chosen]

    def solve_equilibrium(self, nB: float, guess: dict[str, float]) -> dict[str, float]:
        """Numerically solve baryon number, charge neutrality and equilibrium at baryon density nB (fm^-3)."""
        from scipy.optimize import fsolve
        mat = self.network.material
        syms = [self.densities[s] for s in mat]
        q = {c: [float(sp.Rational(str(self.network.species[s].get(c, 0)))) for s in mat] for c in ("B", "Q")}
        eqs = [self.numeric(e) for e in self.equilibrium_conditions()]
        f = sp.lambdify(syms, eqs, "numpy")

        def resid(x):
            x = [max(v, 1e-14) for v in x]
            r = [sum(b * v for b, v in zip(q["B"], x)) - nB, sum(c * v for c, v in zip(q["Q"], x))]
            return r + [float(v) for v in f(*x)]
        sol, info, ier, msg = fsolve(resid, [guess[s] for s in mat], full_output=True, xtol=1e-13)
        if ier != 1:
            raise NSLangError(f"equilibrium solve failed at nB={nB}: {msg}")
        return dict(zip(mat, (float(v) for v in sol)))

    def numeric(self, expr: sp.Expr) -> sp.Expr:
        sub = {p: v for p, (v, _) in self.params.items()}
        sub.update({s: HBARC_MEV_FM for s in expr.free_symbols if s.name == "hbarc"})
        return expr.subs(sub)


class NSLangError(ValueError):
    pass


def without_species(net: Network, absent: set[str]) -> Network:
    """The network with the given species held at zero: every reaction that involves one of them is dropped."""
    kept = {k: r for k, r in net.reactions.items() if not absent & set(r["in"] + r["out"])}
    return Network(f"{net.name}-without-{'-'.join(sorted(absent))}", net.species, kept)


def _declare(name: str, ctx: dict, where: str) -> sp.Symbol:
    if name in RESERVED or keyword.iskeyword(name):
        raise NSLangError(f"{where}: '{name}' is reserved (built-in, sympy constant or Python keyword)")
    if any(str(k) == name for k in ctx):
        raise NSLangError(f"{where}: '{name}' is already declared (density, built-in, param or define); "
                          f"redeclaration and shadowing are refused")
    return sp.Symbol(name)


def compile_model(text: str) -> TypedModel:
    nets, _ = load()
    name, network, model = None, None, None
    hbarc, ctx = sp.Symbol("hbarc", positive=True), {}
    seen: set[str] = set()
    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        head, _, rest = line.partition(" ")
        where = f"line {lineno}: {line}"
        if head in ("model", "network", "energy"):
            if head in seen:
                raise NSLangError(f"{where}: '{head}' may appear only once")
            seen.add(head)
        if head == "model":
            name = rest.strip()
        elif head == "network":
            if rest.strip() not in nets:
                raise NSLangError(f"{where}: unknown network")
            network = nets[rest.strip()]
            errs = network.check()
            if errs:
                raise NSLangError(f"{where}: network fails conservation: {errs}")
            model = TypedModel(name or "unnamed", network)
            ctx = {hbarc: HBARC}
            ctx.update({n: DENSITY for n in model.densities.values()})
            model.ctx = ctx
        elif model is None:
            raise NSLangError(f"{where}: declare 'network' before {head}")
        elif head == "absent":
            if set(ctx) != {hbarc, *model.densities.values()}:
                raise NSLangError(f"{where}: 'absent' must come directly after 'network'")
            gone = set(rest.split())
            unknown = gone - set(model.network.material)
            if not gone or unknown:
                raise NSLangError(f"{where}: absent species must be material species of the network; "
                                  f"unknown: {sorted(unknown)}")
            model.network = without_species(model.network, gone | model.absent)
            model.absent |= gone
            errs = model.network.check()
            if errs:
                raise NSLangError(f"{where}: reduced network fails conservation: {errs}")
            ctx = {hbarc: HBARC}
            ctx.update({n: DENSITY for n in model.densities.values()})
            model.ctx = ctx
        elif head == "param":
            m = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*([-+0-9.eE]+)\s+(\S+)", rest)
            if not m:
                raise NSLangError(f"{where}: expected 'param NAME = NUMBER UNIT'")
            sym = _declare(m.group(1), ctx, where)
            try:
                value = float(m.group(2))
            except ValueError as exc:
                raise NSLangError(f"{where}: '{m.group(2)}' is not a number") from exc
            d = parse_dim(m.group(3))
            model.params[sym] = (value, d)
            ctx[sym] = d
        elif head == "define":
            m = re.fullmatch(r"([A-Za-z_]\w*)\s*:\s*(\S+)\s*=\s*(.+)", rest)
            if not m:
                raise NSLangError(f"{where}: expected 'define NAME : UNIT = EXPR'")
            sym, want = _declare(m.group(1), ctx, where), parse_dim(m.group(2))
            expr, got = _parse_typed(m.group(3), ctx, where)
            if got != want:
                raise DimensionError(f"{where}: define {sym} declared {want} but its expression is {got}")
            model.defines[sym] = (expr, want)
            ctx[sym] = want
        elif head == "energy":
            expr, got = _parse_typed(rest, ctx, where)
            if got != ENERGY_DENSITY:
                raise DimensionError(f"{where}: energy must be MeV/fm^3, got {got}")
            model.energy = expr
        elif head == "assert":
            if rest.strip() not in SUPPORTED_ASSERTS:
                raise NSLangError(f"{where}: assert '{rest.strip()}' is not checked in v0.1 (supported: "
                                  f"{sorted(SUPPORTED_ASSERTS)}); refusing rather than ignoring it")
            model.asserts.append(rest.strip())
        else:
            raise NSLangError(f"{where}: unknown statement '{head}'")
    if model is None or model.energy is None:
        raise NSLangError("a model needs 'network' and 'energy'")
    eps = model.expanded_energy()
    missing = [s for s, n in model.densities.items() if n not in eps.free_symbols]
    if missing:                         # rule T-Species: mu = 0 identically would let the particle appear for free
        raise NSLangError(f"species {missing} do not enter the energy, so their chemical potential is identically 0 "
                          f"and equilibrium would create them at no cost; give them an energy term or declare "
                          f"them 'absent'")
    for s, mu in model.chemical_potentials().items():
        d = _typed(mu, ctx, f"derived mu_{s}")
        if d != ENERGY:
            raise DimensionError(f"derived mu_{s} has dimension {d}, expected MeV")
    if model.pressure() != 0 and _typed(model.pressure(), ctx, "derived pressure") != ENERGY_DENSITY:
        raise DimensionError("derived pressure is not MeV/fm^3")
    if "complete" in model.asserts:
        h, d = model.network.hierarchy(), model.network.composition_directions()
        if h["all"] != d:
            raise NSLangError(f"assert complete failed: reaction rank {h['all']} < composition directions {d}")
    return model


_BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
           ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a**b}
_UNARY = {ast.UAdd: lambda a: a, ast.USub: lambda a: -a}


def _check_arithmetic(node: ast.AST, names: dict, where: str) -> float | None:
    """Accept only numbers, declared names, + - * / **, and calls to FUNCTIONS; refuse every other Python construct.

    sympy's parser evaluates its input as Python, so this check is what keeps model text from being code: attribute
    access, indexing, strings, keywords, lambdas and comprehensions never reach it. Returns the value of a purely
    numerical subexpression (None if it contains a name), so that a literal such as 9**9**9 is refused instead of being
    expanded to billions of digits."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)
    elif isinstance(node, ast.Name):
        if node.id in FUNCTIONS:
            raise NSLangError(f"{where}: function '{node.id}' needs an argument list")
        if node.id not in names:
            raise NSLangError(f"{where}: undeclared symbol '{node.id}'")
        return None
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        a, b = _check_arithmetic(node.left, names, where), _check_arithmetic(node.right, names, where)
        if isinstance(node.op, ast.Pow) and b is not None and abs(b) > 100:
            raise NSLangError(f"{where}: exponent {b:g} is out of range (|exponent| <= 100)")
        if a is None or b is None:
            return None
        value = _BINARY[type(node.op)](a, b)
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        a = _check_arithmetic(node.operand, names, where)
        if a is None:
            return None
        value = _UNARY[type(node.op)](a)
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords and node.args:
        if node.func.id not in FUNCTIONS:
            raise NSLangError(f"{where}: '{node.func.id}' is not a function (available: {sorted(FUNCTIONS)})")
        for a in node.args:
            _check_arithmetic(a, names, where)
        return None
    else:
        raise NSLangError(f"{where}: '{type(node).__name__}' is not allowed; expressions may use only numbers, declared "
                          f"names, + - * / ** and {sorted(FUNCTIONS)}")
    if isinstance(value, complex) or not math.isfinite(value):
        raise NSLangError(f"{where}: a numerical constant is not a finite real number")
    return value


def _parse_typed(src: str, ctx: dict, where: str) -> tuple[sp.Expr, Dim]:
    """Parse src twice: unevaluated (typed first, rule T-Raw) and evaluated (typed again, then returned)."""
    local = {str(k): k for k in ctx}
    local.update({"pi": sp.pi, **FUNCTIONS})
    if len(src) > MAX_EXPR_CHARS:
        raise NSLangError(f"{where[:80]}...: expression is longer than {MAX_EXPR_CHARS} characters")
    try:
        _check_arithmetic(ast.parse(src.strip(), mode="eval").body, local, where)
    except (SyntaxError, ValueError, RecursionError, MemoryError, ZeroDivisionError, OverflowError) as exc:
        if isinstance(exc, NSLangError):
            raise
        raise NSLangError(f"{where}: cannot parse expression ({exc})") from exc
    try:
        raw = sp.parse_expr(src, local_dict=dict(local), evaluate=False)
        expr = sp.sympify(src, locals=dict(local))
    except (sp.SympifyError, SyntaxError, TypeError, TokenError) as exc:
        raise NSLangError(f"{where}: cannot parse expression ({exc})") from exc
    got_raw = _typed(raw, ctx, where + " [as written]")
    got = _typed(expr, ctx, where) if expr != 0 else got_raw
    if got != got_raw:
        raise DimensionError(f"{where}: simplification changed the dimension from {got_raw} to {got}")
    return expr, got_raw


def _typed(expr: sp.Expr, ctx: dict, where: str) -> Dim:
    try:
        return dim_of(expr, ctx)
    except DimensionError as exc:
        raise DimensionError(f"{where}: {exc}") from exc

# Curated distribution API; generated without modifying kernels.
__all__ = ['NSLangError', 'TypedModel', 'compile_model', 'without_species']
__api_stability__ = {'NSLangError': 'experimental', 'TypedModel': 'experimental', 'compile_model': 'experimental', 'without_species': 'experimental'}
