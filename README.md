# Neutron Star Decoder

Python tools for conditional cold equations of state (EOS), relativistic stellar
structure, tidal deformability, slow rotation, profiles and branch searches.
Experimental modules support posterior-based likelihood reconstruction, inference
diagnostics, laboratory constraints and JSON table interchange.

**Alpha 0.1.0a0**, with the later fixes listed as unreleased in [CHANGELOG.md](CHANGELOG.md).
Initial target: Linux x86-64, CPython 3.11–3.13. BSD-3-Clause; copyright Eric Meier.
It is part of the **Neutron Stars Decoded** research program (website:
https://neutronstarsdecoded.com). The library does not establish the composition of
any observed neutron star. See [capabilities](docs/CAPABILITIES.md),
[scientific limits](SCIENCE.md) and [disclaimers](DISCLAIMER.md).

## AI development disclosure

**The software was developed substantially using AI-assisted and AI-generated code**
under the direction of Eric Meier, the sole human developer. Generation, review and
passing software tests do not establish scientific validity. See
[AI_DEVELOPMENT.md](AI_DEVELOPMENT.md) and [rights](RIGHTS.md).

## Installation and reproducible examples

Install from source; the package is not on PyPI.

```sh
git clone https://github.com/BlueSupernova/neutron-star-decoder.git
cd neutron-star-decoder
python -m pip install .
python examples/cold_star.py
python examples/experimental_constraints.py
python examples/nslang_model.py
python -m pip install '.[test]'
python -m pytest -q
```

For development without installation, `PYTHONPATH=src python examples/cold_star.py`
and `python -m pytest -q` use only this directory. Tests use synthetic inputs;
no external dataset download is part of the default suite. Optional extras:
`interchange` (jsonschema), `inference` (dynesty), `observations` (h5py for GW files),
`build` (build/twine). Basic imports and the examples need no optional engine.

```python
from nseos import SelfBound
from nsstruct import solve_star
star = solve_star(SelfBound(145.0), 100.0)
print(star.mass, star.radius, star.love_lambda)
# approximately 1.75396545 solar masses, 11.38149586 km, Lambda 115.87496281
```

This is a synthetic conditional bag-model calculation. It is neither a measured
star nor a calibrated QCD prediction. API.md/api.json and compatibility.json list
the supported interfaces and stability tiers. Scientific calibration and API
stability are separate. Typing is partial and floats do not carry checked units.

## Packages

| Package | Scope | Status |
|---|---|---|
| nsunits, nscheck | Constants, conversions, symbolic/dimensional checks | Stable interfaces, bounded checks |
| nseos | Analytic/tabulated cold EOS, Maxwell/CSS hybrids, readers | Provisional; Incompressible experimental |
| nsstruct | TOV, tides, slow rotation, profiles, branch census | Provisional; radial/DiagnosticEOS experimental |
| nsdata, nsframework.resources | Local digest, explicit external table directory | Limited infrastructure |
| nslike | KDE/prior division, NICER/GW marginals, overlap/cache guards | Experimental, no accuracy certificate |
| nsinfer | Importance weights, evidence guards, GP, sensitivity/SBC, populations | Experimental; references remain caller supplied |
| nslab | Gaussian/band constraints, hypernuclear covariance | Experimental; no microscopic mapping supplied |
| nslang | Typed model compiler, reaction conservation/rank/observability bookkeeping | Experimental prototype; arithmetic-only model text, no rates/thresholds |
| nsframework.interchange | Versioned single-phase JSON, sampled thermodynamic screens | Experimental; optional jsonschema |

Dataset URLs and retrieval instructions are in [docs/DATA.md](docs/DATA.md).

### What is not included

- **Data:** the package has no telescope or gravitational-wave data and no published EOS
  tables. You get those separately; [docs/DATA.md](docs/DATA.md) explains how.
- **Physics:** there are no neutron-star cooling models, reaction rates, nuclear
  interaction models or quantum field theory calculations.
- **Plotting:** results are plain numbers and arrays, for use with any plotting library.

[docs/CAPABILITIES.md](docs/CAPABILITIES.md) has the full list.

## Units, inputs and outputs

All EOS pressure P and energy density epsilon: MeV fm^-3; baryon density n: fm^-3;
enthalpy h = integral dP/(epsilon+P) and sound speed squared in units of c^2:
dimensionless. `SelfBound` takes B^(1/4) in MeV, not B in MeV fm^-3.
Tabulated constructors take equal-length one-dimensional n, P, epsilon arrays;
`read_compose_cold` returns that tuple from caller-owned files and refuses a table
with more than one temperature or charge fraction. A table whose first row is above
0.01 fm^-3 has no crust: a generic polytrope then replaces it, which can add
kilometers to the radius, and a MissingCrustWarning is issued. The Haensel reader
converts its documented cgs input columns. Read piecewise-polytrope logp1 is
log10(P1 / dyn cm^-2); g1,g2,g3 are dimensionless adiabatic indices. Hybrid n_t is
fm^-3, jump is Delta epsilon/epsilon_t, cs2 is dimensionless, p_cap is MeV fm^-3.

ColdEOS must supply label, finite supported h_max/p_max, surface_eps, jumps,
eval(h), h_of_p(P), n_of_h(h). eval returns (P, epsilon, d epsilon/dP), the last
dimensionless; jumps are (h, P, epsilon_inner-epsilon_outer). Baryon density may
be unavailable for models lacking chemical normalization; don't invent it.

Structure pc/pressure grids are MeV fm^-3. Star.pc, mass, radius, inertia and
layer_inertia use MeV fm^-3, solar masses, km, g cm^2 and g cm^2 respectively;
compactness, k2, Lambda and inertia_bar are dimensionless. Layer boundaries are h;
optional weights accept n in fm^-3 and return dimensionless factors. `sequence`
returns a StarSequence: a list of Star whose `.failures` lists each central pressure
that could not be solved, with the reason; it also issues a RuntimeWarning.
stable_branches returns list[list[Star]], needs increasing central pressure and never
joins a branch across a failed star; scan returns a
StellarSequence including completeness diagnostics. max_mass and star_of_mass
return Star (mass target in solar masses); branch selection must be explicit
when ambiguous. i_love_fit takes dimensionless Lambda and returns dimensionless Ibar.

Profiles contain r/m in km (profile m is geometrized, NOT solar masses), h,
P/epsilon in MeV fm^-3, n in fm^-3, exp_phi dimensionless, dvdr in km^2.
Layered profiles preserve one-sided phase interfaces. Smooth profiles reject discontinuous EOSs; use profile_layers for interfaces.
RadialResult omega2_km is km^-2, freq_hz is Hz (NaN for unstable omega^2<0),
xi_surface is dimensionless and n_nodes is a count. `fundamental_mode` uses the
equilibrium barotropic adiabatic index with rapid/slow conversion assumptions;
its search bracket s is geometrized km^-2, not Hz. The search starts at a proven lower
bound on the spectrum, and the result is checked to be the lowest mode, for which
n_nodes is 0.

nsunits constants carry cgs units unless their name specifies MeV/fm/km; conversion
functions map their named units and return floats. nscheck symbolic functions use
consistent caller-chosen units: energy_from_pressure -> SymPy expression;
first_law_mismatch -> symbolic difference; check_limit -> bool; first_law_residual
-> dimensionless array (epsilon+P-n*d epsilon/dn)/epsilon. Dim exponents are mass,
length, time, temperature. Checks are advisory, not physical admission certificates.
nsdata.sha256(Path) -> hexadecimal string. nsframework.resources.tables() -> Path
from NS_TOOLKIT_DATA, otherwise FileNotFoundError. No checkout search is performed.

## Domains and errors

Use cold spherical barotropes, slow rotation for I, and supported finite domains.
Central pressure must be finite, positive and <= p_max and the causal limit.
EOS.eval retains its documented endpoint clamping; it is not permission to
extrapolate a star. Tabulated inputs must be positive, finite and monotone;
Maxwell plateaus require from_table. ValueError/AcausalEOSError reject invalid
states; unavailable microphysics raises NotImplementedError or
UnavailableMicrophysicsError. Branch methods can raise AmbiguousMassError,
IncompleteCensusError or OpenEndedSequenceError; solver failure raises RuntimeError.
File readers propagate I/O and parsing errors. No general error-code taxonomy is
imposed on existing kernels. Examine original docstrings for per-method details.

The legacy acausal_benchmark attribute no longer authorizes exemptions. Exact
Incompressible objects and explicit DiagnosticEOS(eos, reason) wrappers permit
acausal numerical diagnostics. DiagnosticEOS is EXPERIMENTAL; it delegates the
EOS interface and requires a nonblank reason. Domain/surface/finite-state checks
still apply. Star/Profile/LayeredProfile/RadialResult retain diagnostic_reason and
physical_validated=False. No result establishes physical admission. The historical
Read constructor's explicit acausal option now returns this wrapper. Missing
baryon normalization raises rather than inventing density.


## Scientific limitations

Bounded software checks do not establish physical EOS calibration, whole-domain
solver correctness, complete branch/spectral coverage or observational inference.
The stable near-critical radial benchmark remains **0.156886 vs 0.180 kHz**,
failing its unchanged 0.01-kHz tolerance. Its precision claim is excluded; the
radial API is explicitly experimental. The unstable reference is an e-folding
time (0.595 vs 0.618 ms), not a negative frequency.

Likelihood support/depth/bootstrap diagnostics do not bound unresolved KDE bias.
The legacy accuracy certificate is withdrawn and always reports accepted=False.
An exact pointwise likelihood does not validate an outer evidence integral.
Experimental evidence acceptance also requires an independent integration reference;
the program cannot verify the truth of a caller's declared reference or prior.
Keep solver, interpolation, physical model, observational and selection errors separate.
See [VERIFICATION.md](VERIFICATION.md) for executed versus skipped checks.

## Contributing

Bug reports, corrections and new features are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md)
for how to report a problem, propose a change and run the tests.

## Citation and attribution

Cite Eric Meier, *Neutron Star Decoder*, version 0.1.0a0, using CITATION.cff.
The repository is https://github.com/BlueSupernova/neutron-star-decoder.
Also cite the original scientific methods and datasets used in an analysis;
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) records the release's sources.
[Release steps](docs/PUBLICATION.md) are for maintainers.
