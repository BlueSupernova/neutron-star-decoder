# Verification scope

The earlier Linux preparation recorded 381 required-data science/framework tests,
62 unchanged goldens and six Linux wheel/sdist installations on CPython
3.11–3.13. Those are historical results on earlier artifacts. They are not a
fresh installation or full-data verification of this export. The completed
November 24 source-only preparation separately recorded 21 packaging tests passing
with one Windows symlink skip, 12 source tests passing and two installation smokes.
That baseline established the source-only alpha policy; those are historical checks,
not new verification performed in this task.

Final packaging verification executed on Linux x86-64, CPython 3.12.14 in an
existing scientific environment: 148 standalone tests passed, with one retained
SciPy quadrature roundoff warning in an analytic comparator. This includes the
notch failure control. 24 exporter/license/public-boundary/bundle tests passed; both wheel
and sdist were built without environment isolation, passed exact payload/member/
dependency checks and strict Twine metadata checks. The three synthetic examples
were executed. ZIP/payload integrity and bounded privacy scans, repeated export
comparison and negative controls are recorded in the private incremental audit.
No new installation verification is claimed. The first suite run had 102 passes
and one missing-optional-parser failure; the corrected GW hash gate is covered
by an explicit import-order regression. Earlier failure evidence is preserved.
NumPy 2.5.4, SciPy 1.18.1, SymPy 1.14.0, mpmath 1.3.0, PyYAML 6.0.3,
pytest 9.1.1 and jsonschema 4.26.0 were observed in this environment.

The standalone suite uses synthetic inputs: frozen SelfBound values and refinement,
synthetic table/Maxwell models, units, invalid-domain/diagnostic controls,
CAR likelihood/lab/JSON regressions, cache integrity and inference controls.
The positive-support notch regression preserves the withdrawn accuracy heuristic's
failure: about 0.080048 nat heuristic half-width versus 6.884432 nat actual error.
A test passing here means that this failure remains labeled uncertified.

The stable near-critical radial reference remains 0.156886 vs 0.180 kHz,
outside the unchanged 0.01-kHz tolerance; its precision claim is excluded.
Finite branch refinement does not establish completeness; SelfBound is conditional
mathematical matter. No physical calibration or observational accuracy is certified.

Skipped in this final packaging task: separate clean-environment installation;
new Linux multi-version execution; full pinned external-data/golden suite;
Windows/macOS; Julia/Lean; actual dynesty execution and real-data HDF5 parsing (those optional engines were absent). These are not successes. Public CI is supplied but
has not run for the future public repository. Historical account-level hosted
CI blocks are not treated as passed tests or a new software defect.
