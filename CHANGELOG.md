# Changelog

## Unreleased

Fixed:

- **Security:** NSLang model text could run Python code. Expressions are now limited to
  arithmetic on declared names. Do not compile untrusted models with earlier copies.
- **Wrong results:** `fundamental_mode` could return the first overtone of a strongly
  unstable star and so report it as stable (for example the B^(1/4) = 145 MeV bag star at
  P_c = 700 MeV fm^-3). The search now starts at a proven lower bound and the result is
  checked to be the lowest mode. Results for stars it already handled are unchanged, except
  that `n_nodes`, which was affected by rounding at the surface, is now 0.
- `sequence` dropped failed stars silently, and `stable_branches` could then join two
  branches across the gap. Failures are now listed in `.failures` and announced.
- `DiagnosticEOS` could not be pickled or copied.
- `read_compose_cold` mixed the rows of tables with several temperatures or charge
  fractions; it now refuses them.
- Out-of-range input is refused: bag constants and densities that are not positive numbers,
  reversed pressure ranges in `scan`, negative or empty weights in `kish_ess`, ranks outside
  0..n_post in `sbc_uniformity`. Mass populations with no allowed mass return -inf.
- Text files are read as UTF-8 on every platform.
- Eleven wrong entries in `api.json`/`API.md`.
- CI could not build the package, because it assumed setuptools was already installed.

Added:

- `MissingCrustWarning` for tables without crust rows, and `StarSequence`.
- Physics tests against an independent solver, closed forms and published values, and
  `tests/mutants.py`, a list of deliberate errors that the tests must catch.
- Contribution guidelines, and a plainer README.
- `scripts/release_files.py`, which rebuilds the generated files. Their hashes are checked
  for version tags, not in the ordinary test suite. CI also covers Windows and macOS.

## 0.1.0a0 — initial alpha, prepared for publication

Preserves the previously agreed alpha version and modular import architecture.
Names the distribution neutron-star-decoder and the project Neutron Star Decoder.
Retains the approved cold EOS/TOV/tides/slow-rotation/profile/branch core and
explicit experimental radial/diagnostic interfaces. Integrates reviewed causal
safeguards and provenance fields already present in the prepared core.

Adds experimental nslike, nsinfer, nslab and JSON interchange after review of
CAR-04/06/07/08/09 fixes. Likelihood guards preserve estimator-zero uncertainty,
reject incompatible node arrays and enforce registered observation/content
identities; laboratory inputs reject invalid uncertainty/prediction values;
JSON rejects duplicate/nonfinite provenance and uses corrected edge derivatives.
The legacy likelihood certificate remains withdrawn. No golden or tolerance changed.

Adds standalone synthetic tests, examples, documentation, public CI, exact payload
manifest and deterministic ZIP export. Public resources require an explicit
external-data directory; private checkout locators are removed. BSD-3-Clause,
Eric Meier attribution, scientific disclaimers and AI development disclosure retained.
No dataset redistribution, PyPI upload or public GitHub publication is performed.

Includes current NSLang v0.1 as an experimental prototype: explicit units, reaction
conservation/rank checks, typed model IR and synthetic equilibrium demo. Its
44 existing adversarial/acceptance cases accompany the source. No rates,
threshold-aware equilibrium, physical admissibility or independent validation is claimed.
