# Changelog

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
