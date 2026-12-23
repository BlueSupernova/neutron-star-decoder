# NSLang v0.1 — formal specification

*Revised 2026-12-18 after the PR #393 integration review: rules T-Raw and T-Species, restricted T-Zero, name
rules and the `absent` statement. Earlier text is changed in place; the changes are listed in §6.*

Status: prototype, built by Claude on 2026-12-17, independent verification pending (contract
[C-NSLANG](NSLANG_CONTRACT.md)). This page is the reference; where the code and this page disagree, the
disagreement is a bug and the page states the intent.

NSLang is two things, kept separate on purpose:

1. a **domain-specific language embedded in Python**: a model is a short text file (or string) that Python compiles
   with `nslang.compile_model`, and the result is an ordinary Python object (`TypedModel`) holding sympy expressions;
2. a **formally specified mathematical representation**: the typed intermediate representation (IR) below, with
   typing judgments and a stated semantics, so the checks can be audited, re-implemented independently or handed to
   a proof assistant without reading the Python.

The design rule from the owner discussion on 2026-12-17: add a language feature only when a live project needs it.
v0.1 serves CORE-SPEC stage A1 (reaction and conservation database) and the equilibrium layer of A2.

## 1. Dimensions

A dimension is a pair of rational exponents over two base dimensions, energy **E** (unit MeV) and length **L**
(unit fm):

    Dim ::= E^a L^b      a, b ∈ ℚ

Dimensions form a free abelian group under multiplication (add exponents) with rational powers (scale exponents).
The dimensionless element is **1** = E⁰L⁰. Natural units are not assumed: ħc = 197.3269804 MeV fm (CODATA 2018, from
`nsunits.HBARC_MEV_FM`) is a typed constant `hbarc : E L`, so a Fermi momentum ħc(3π²n)^{1/3} is checked, not
silently assumed.

Named units (`units.NAMED`): `1`, `MeV : E`, `fm : L`, `fm^-1 : L⁻¹`, `fm^-3 : L⁻³`, `fm^3 : L³`, `MeV/fm^3 : E L⁻³`,
`MeV*fm : E L`, `MeV^-1 : E⁻¹`, and composites parsed by `parse_dim` (products, quotients and integer or rational
powers of named units).

## 2. Concrete syntax (EBNF)

One statement per line; `#` begins a comment that runs to the end of the line.

    model      ::= { line }
    line       ::= [ stmt ] [ "#" { any } ] NEWLINE
    stmt       ::= "model" NAME
                 | "network" NAME                          (* a network of reactions.yaml *)
                 | "absent" SPECIES { SPECIES }            (* species held at zero; see §4 rule 3 *)
                 | "param" NAME "=" NUMBER UNIT
                 | "define" NAME ":" UNIT "=" EXPR
                 | "energy" EXPR
                 | "assert" "complete"
    EXPR       ::= sympy expression over: declared NAMEs, densities n_<species>, hbarc, pi, numbers,
                   + - * / **, sqrt, exp, log, asinh, Max, Min, parentheses
    NAME       ::= [A-Za-z_][A-Za-z0-9_]*
    UNIT       ::= a string accepted by parse_dim

Ordering: `network` must precede `param`, `define`, `energy` and `assert`; `absent`, if present, comes directly
after `network`. `model`, `network` and `energy` appear at most once. A `define` may use only names declared
before it (no recursion). Density symbols are fixed by the network: species `s` gives `n_s`, with `-` written `m`
and `+` written `p` (`Sigma-` → `n_Sigmam`).

Names (added 2026-12-18): a `param` or `define` NAME may not equal a density name, `hbarc`, `pi`, a listed
function, a sympy constant (`E`, `I`, `oo`, `zoo`, `nan`) or a Python keyword, and no name may be declared twice.
Shadowing and redeclaration are refused, not resolved.

Lexical safety (rewritten 2026-12-23): before sympy sees an EXPR, its Python syntax tree is checked against a short
list: finite real numbers, declared names, `+ - * / **`, and calls to the listed functions with positional arguments.
Everything else (attributes, indexing, strings, comparisons, lambdas, keywords) is refused. A purely numerical
exponent must not exceed 100 in magnitude, and an EXPR may have at most 10,000 characters. The earlier check looked at
identifier tokens only and could be bypassed to run code. The new check is not a limit on computing time.

## 3. Typing judgments

A context Γ maps symbols to dimensions. It starts as {hbarc : E L} ∪ {n_s : L⁻³ for every material species s}, and
each `param x = v U` and `define x : U = e` extends it with x : ⟦U⟧. The judgment Γ ⊢ e : D is defined by:

    (T-Num)    Γ ⊢ c : 1                         for a number c, π or e
    (T-Var)    Γ ⊢ x : Γ(x)                      x ∈ dom Γ; otherwise ill-typed (fail closed)
    (T-Zero)   a literal 0 written as such takes the dimension of its siblings in a sum, Max, Min, Piecewise or
               comparison; an expression that only simplifies to 0 (x − x) gets no such freedom
    (T-Add)    Γ ⊢ e₁ : D, …, Γ ⊢ eₖ : D  ⟹  Γ ⊢ e₁ + … + eₖ : D
    (T-Mul)    Γ ⊢ eᵢ : Dᵢ  ⟹  Γ ⊢ ∏ eᵢ : ∏ Dᵢ
    (T-Pow)    Γ ⊢ e : D, r ∈ ℚ a literal  ⟹  Γ ⊢ e^r : D^r
    (T-PowD)   Γ ⊢ e : 1, Γ ⊢ f : 1  ⟹  Γ ⊢ e^f : 1          (symbolic exponents need dimensionless base)
    (T-Fn)     Γ ⊢ e : 1  ⟹  Γ ⊢ φ(e) : 1     for φ ∈ {exp, log, sinh, cosh, tanh, asinh, sin, cos, ...}
    (T-Abs)    Γ ⊢ e : D  ⟹  Γ ⊢ |e| : D;   Max, Min and Piecewise need all branches of one D, and each
               Piecewise condition must compare operands of one dimension
    (T-Step)   Γ ⊢ e : D  ⟹  Γ ⊢ Heaviside(e) : 1   (a step of a dimensionful argument is a pure number)
    (T-Diff)   Γ ⊢ e : D, Γ ⊢ x : Dₓ  ⟹  Γ ⊢ ∂ᵏe/∂xᵏ : D Dₓ⁻ᵏ
    (T-Fun)    Γ ⊢ f(x…) : Γ(f(x…))              for an undefined function declared in Γ

Any expression not covered by a rule is ill-typed. The checker (`units.dim_of`) implements exactly these rules over
sympy trees and raises `DimensionError` otherwise.

    (T-Raw)    the judgments apply to the expression as written. The compiler parses every EXPR twice, once with
               sympy evaluation off and once on; the unevaluated tree must type, the evaluated tree must type to the
               same D, and only then is the evaluated tree kept. Without this, sympy's automatic simplification
               (n − n → 0, x·y/y → x) could erase an ill-typed subterm before the checker sees it (found in the
               PR #393 review, 2026-12-18; regression tests `test_cancellation_cannot_hide_a_dimension_error`).

## 4. Model well-formedness

A model M = (network N, params P, defines D, energy ε) is **well-formed** when, in order:

1. **Declared.** Every identifier in every EXPR is in Γ or a listed function (§2).
2. **Typed.** For each `define x : U = e`, Γ ⊢ e : ⟦U⟧; and Γ ⊢ ε : E L⁻³, both under (T-Raw).
3. **Species (T-Species, 2026-12-18).** Let ε̂ be ε with every define substituted (and simplified). Every material
   species s of the network must occur in ε̂: n_s ∈ free(ε̂). Otherwise μ_s ≡ 0 and the equilibrium conditions would
   let that particle appear at no energy cost, which no physical model intends. Such a model is refused unless s is
   declared `absent`, which removes s and every reaction involving s from the network before any other check
   (composition directions, completeness and equilibrium are then those of the reduced network, and n_s is no
   longer a declared name). v0.1 accepted μ_s ≡ 0 as a dimension-polymorphic zero; that is withdrawn.
4. **Derived types.** For each material species s, μ_s = ∂ε̂/∂n_s must satisfy Γ ⊢ μ_s : E, and
   P = Σ_s μ_s n_s − ε̂ must satisfy Γ ⊢ P : E L⁻³ (or P ≡ 0). By (T-Diff) these follow from 2 whenever ε̂ is a
   differentiable expression in the densities, so a failure here signals a defect in the checker, not the model;
   the check is kept as a guard.
5. **Conserved.** Every reaction of N conserves B, Q, L_e and L_μ; strong reactions conserve S; weak reactions
   change S by at most 1; nonleptonic reactions contain no leptons; leptonic reactions contain at least one.
6. **Complete** (only if `assert complete`). rank S = dim ker C, where S is the stoichiometric matrix of N over
   material species and C is the conserved-charge matrix (rows B and Q) over the same species.

Any other `assert` is refused with an error in v0.1. An unchecked assertion is never accepted silently.

## 5. Semantics

**Reaction network.** Material species exclude those marked `escapes` (neutrinos). For reaction j with stoichiometric
column νⱼ over material species, ν_{sj} = (number produced) − (number consumed). S = [ν₁ … ν_R].

**Composition space.** A composition change δn is admissible when it conserves baryon number and charge: C δn = 0.
The number of independent composition directions is d = dim ker C = (number of material species) − rank C.

**Relaxation hierarchy.** Order reaction classes by speed: strong ≫ nonleptonic weak ≫ leptonic weak. The hierarchy
is (rank S_strong, rank S_{strong ∪ nonleptonic}, rank S). Directions beyond the second entry relax only on leptonic
time scales. This is a statement about which directions can relax, not about rates.

**Equilibrium.** For a complete network, chemical equilibrium is Sᵀμ = 0 with μ_ν = 0 for escaping neutrinos
(neutrino-transparent matter). `equilibrium_conditions()` returns one equation per linearly independent column of S,
chosen greedily in database order. Together with baryon number Σ B_s n_s = n_B and neutrality Σ Q_s n_s = 0 this
closes the system; `solve_equilibrium(n_B, guess)` solves it numerically (MINPACK hybrd) and raises on failure.
Equivalent form: μ lies in the row space of C, μ_s = B_s μ_B + Q_s μ_Q, as in the 2026-12-16 NSL prototype.

**Observability.** An observation rule is a linear map H from reaction extents ξ ∈ ℝᴿ to measured counts y = Hξ
(rules in `reactions.yaml`: escaping-particle count, strangeness change, or production of listed species). Reaction
extents in ker H are unseen; the composition velocities they produce are S·ker H. `hidden_directions(rule)` returns
dim col(S·N_H) and a basis, where N_H spans ker H. A nonzero result means that observation alone cannot tell those
composition changes apart from no change.

## 6. What is verified where

| Property | Where | Kind |
|---|---|---|
| Dimension rules T-* | `units.dim_of`; tests `test_*dimension*`, `test_fractional_power…`, `test_derivative…` | executable checker |
| Model well-formedness 1–6 | `ir.compile_model`; tests `test_ill_typed_models_are_rejected`, `test_assert_complete_fails…` | executable checker |
| T-Raw, T-Species, names (2026-12-18) | adversarial tests `test_cancellation_…`, `test_unconstrained_particle_appearance_…`, `test_absent_species_…`, `test_names_cannot_be_shadowed_…`; all 21 must-refuse cases were confirmed to pass through the pre-fix compiler | executable checker |
| Conservation of the shipped networks | `Network.check`; `test_database_networks_conserve_every_charge` | exact rational arithmetic |
| Ranks, hierarchy, observability | sympy exact ranks; `test_composition_directions_and_hierarchy`, `test_observability…` | exact |
| Equilibrium numerics | cross-check against an independent closed form (lateral pilots `common.beta_equilibrium`), rel. 1e-7 | numerical |
| Soundness of the type rules | not proved; a mechanized statement is a FORMAL-VERIFICATION item in CORE-TOOLS | open |

## 7. Not in v0.1 (add only when a project needs it)

Temperature and entropy (finite-T models), reaction rates and time scales (CORE-SPEC A2), thermodynamic consistency
and causality assertions (the 2026-12-16 prototype checks these numerically; to be ported when A3 needs them),
SMT-LIB export, unit-carrying arrays, and gravitational units (km, M☉) for structure equations.
