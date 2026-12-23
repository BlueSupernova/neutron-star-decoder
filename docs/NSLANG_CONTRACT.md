# C-NSLANG — `nslang` (v0.1)

**Status:** built by Claude on 2026-12-17, hardened 2026-12-18 · independent verification: pending
**Ledger:** none (prototype; the acceptance tests are in `historical research source`)

## Purpose
A small modeling language for dense-matter models, embedded in Python, with a formally specified typed
representation ([SPEC.md](NSLANG_SPEC.md)). It catches the program's recurring error class (unit slips, forgotten
ħc, an energy density added to a density) at compile time, derives chemical potentials, pressure and equilibrium
conditions instead of hand-coding them, and answers structural questions about reaction networks: how many
composition directions exist, which reaction classes relax them, and which ones a given observation cannot see.
Serves CORE-SPEC stage A1 (reaction and conservation database) and CORE-TOOLS (NSLang, formal verification) in
`historical research source`. It supersedes the 2026-12-16 prototype
`historical research source` for typing and networks; that prototype's numerical
consistency and causality checks are not yet ported.

## Interface
- `nslang.units`: `Dim(e, l)` (rational exponents of MeV and fm), `parse_dim(str) -> Dim`,
  `dim_of(expr, ctx) -> Dim` (raises `DimensionError`), constants `ONE, ENERGY, LENGTH, DENSITY, ENERGY_DENSITY,
  HBARC`; `HBARC_MEV_FM` is re-exported from `nsunits`.
- `nslang.reactions`: `load(path=reactions.yaml) -> (networks, observations)`; `Network.check() -> list[str]`,
  `.stoich(classes)`, `.composition_directions() -> int`, `.hierarchy() -> {strong, strong+nonleptonic, all}`,
  `.hidden_directions(rule) -> (int, basis)`; `report()`.
- `nslang.ir`: `compile_model(text) -> TypedModel` (raises `DimensionError` or `NSLangError`);
  `without_species(network, absent) -> Network`; `TypedModel.absent` (species declared absent);
  `TypedModel.chemical_potentials()` (MeV), `.pressure()` (MeV fm⁻³), `.equilibrium_conditions()`,
  `.solve_equilibrium(nB [fm⁻³], guess) -> {species: density fm⁻³}`.

## Equations and sources
Typing rules and semantics: SPEC.md §3–5 (derived here; standard dimensional analysis). Reaction lists are standard
(Haensel, Potekhin & Yakovlev 2007, *Neutron Stars 1*; Haensel, Levenfish & Yakovlev 2002, A&A 381, 1080 for
hyperon channels; Alford & Haber 2021, arXiv:2009.05181 for nonleptonic strangeness channels), *not re-verified
against the primary text*. They are lists of allowed processes, not rate claims.

## Validated scope
- Dimension rules: sums, products, rational powers, transcendental arguments, derivatives, undefined functions
  (`analytic`, exact).
- Conservation of every shipped reaction (`analytic`, exact rationals) and a planted violation (missing antineutrino).
- Ranks and hierarchies: npeμ (2; 0/0/2), hyperonic (6; 3/4/6), quark (3; 0/1/3) (`analytic`, exact).
- Observability: neutrino counting hides both npeμ directions; charged-lepton production hides none; for the
  hyperonic network it hides 4, strangeness change hides 5 (`analytic`, exact).
- Equilibrium: proton fraction of the demo npeμ model (S₀ = 32, L = 50 MeV) at 0.16–0.80 fm⁻³ against an
  independent closed form (`program`, rel. 1e-7; the solver tolerance is 1e-13).
- Six planted model errors rejected; an incomplete network fails `assert complete`.
- Hardening, 2026-12-18 (PR #393 review): the unevaluated parse tree is typed before simplification (T-Raw), a
  material species missing from the energy is refused unless declared `absent` (T-Species), and names cannot shadow
  densities, built-ins, sympy constants or keywords, or be redeclared. 22 regression cases added (44 in total): 21
  must be refused and all 21 passed through the pre-fix compiler; one checks that honest cancellations (mN/mN)
  still compile.
- Parser, 2026-12-23: expressions are arithmetic only (SPEC.md §2). Attribute access, indexing,
  strings, huge numerical powers and other Python constructs are refused; 34 cases are tested.

## Known limitations and out of scope
Zero temperature only; T-Species checks only that every density enters the energy, not that its term is physically
sensible (a constant μ, or a negative mass, still passes); no rates or time scales; no thermodynamic-consistency or causality assertion (refused, not
ignored); `solve_equilibrium` needs a starting guess and does not handle species thresholds (a species absent at the
given density makes the solve fail rather than return zero). Not for physically meaningful bounds unless the model
also passes the nuclear-matter admissibility gate. Soundness of the type rules is not mechanically proved.

## Acceptance criteria for v0.2
1. Threshold-aware equilibrium: species with zero density below their threshold, tested on npeμ where muons appear at
   μ_e = m_μ (0.1286 fm⁻³ for the demo model, from the independent closed form).
2. `assert consistent` (Euler pressure equals n_B² d(ε/n_B)/dn_B along the equilibrium path, rel. 1e-6) and
   `assert causal` over a declared density range.
3. Linear-response layer for CORE-SPEC A2: given rates Γⱼ, the relaxation matrix and its eigen-times, tested against
   the two-component analytic bulk-viscosity formula.

## Verification checklist
Re-derive the ranks in §Validated scope by hand from `reactions.yaml`; recompute the demo proton fractions with an
independent code; try to construct a well-typed model whose derived μ fails to type (should be impossible by T-Diff).
