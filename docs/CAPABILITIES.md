# Capability and evidence boundary

"Stable" means an API commitment. "Provisional" means a reviewed evolving API.
"Experimental" means useful code with limited validation; it is distributed for
inspection and bounded use, not promoted to calibrated physical inference.

| Functionality | Included status and limitations |
|---|---|
| Constants, unit conversions, symbolic checks, local file hashing | Stable interfaces; tests do not prove every scientific application |
| Analytic bag model, tabulated cold EOS, piecewise polytropes, Maxwell/CSS hybrids | Provisional; source calibration and first-law/interpolation validity remain caller obligations |
| TOV, static tides, slow-rotation inertia, smooth/layered profiles | Provisional; conditional cold spherical models, no rapid rotation or full dynamics |
| Branch census | Provisional; finite refinement cannot exclude arbitrarily narrow missing branches |
| Radial modes, incompressible benchmark, explicit DiagnosticEOS | Experimental; near-critical stable precision benchmark fails; no spectral completeness or physical admission |
| NICER/GW likelihood tools, prior division, cache/overlap guards | Experimental; no general smoothing-bias/coverage certificate; dataset prior annotations require source review |
| Evidence guards, populations, GP/SBC/sensitivity, nested-sampling wrapper | Experimental; diagnostics depend on caller inputs, independent reference and model/selection assumptions |
| Gaussian/band laboratory constraints, hypernuclear covariance | Experimental; bands are correlated envelopes, no ab-initio prediction or nuclear interaction supplied |
| JSON cold-table interchange | Experimental single-phase schema; sampled screens only, not a continuum proof |
| NSLang typed models and reaction bookkeeping | Experimental prototype: exact charge/rank checks, typed SymPy IR and bounded synthetic equilibrium; no rates, thresholds or physical admission |
| Cooling, dynamical reaction networks, crust, glitches, r-modes, pairing/nuclear microphysics | Deferred from this alpha under the prior boundary; separate model/data contracts and admission are required |
| nsqft | Deferred under the prior boundary; partial experimental QFT kernels do not provide a calibrated stellar EOS or complete four-loop subtraction |
| Observational atlas, discovery pipelines, GPU/AFQMC and newer mathematical prototypes | Retained in the research program; research-specific data/provenance/runtime and unresolved review do not form standalone public APIs |
| Visualization, Julia and Lean | Deferred companions; Python runtime needs none of them |

This release makes no new composition, discovery, theorem-priority or calibrated
observational-accuracy claim. A module's availability does not reopen failed
physical or inference gates in the research program.

## Experimental units and conventions

Likelihood/evidence values and their errors are natural logarithms (nats).
NICER arrays carry mass in solar masses and equatorial radius in km; q=m2/m1≤1
and tidal Lambda are dimensionless. GWTC-1 input masses are detector frame;
the loader reports its source-frame chirp mass and the distance/redshift convention.
The fixed-chirp-mass approximation is conditional and is not a full event likelihood.
Population normalization/branch weights must be declared when comparing EOSs.

nslab predictions and errors use the constraint's declared unit (fm for neutron
skins, MeV for hypernuclear binding energies); covariances use its square.
Band grids/predictions must share the caller's unit convention; default
n_independent=1 treats a published correlated envelope as one constraint.
nsinfer generic coordinates carry caller-defined units; importance weights and
SBC ranks are dimensionless. Sampler error is not an inner-likelihood error bound.
The depth-model metadata uses Python JSON's Infinity convention for unbounded
synthetic diagnostic bins. The script that produced that file is not in this package.
The file is not a cold-table interchange record. Interchange
accepts only its strict finite, versioned schema with explicit units/provenance.

NSLang expressions may contain only numbers, declared names, + - * / ** and the
listed functions; anything else is refused before SymPy sees it. That keeps model text
from running code. It is not a limit on computing time: SymPy can be slow on a long
expression, so run untrusted models under a time limit. Dimension checks and exact reaction conservation/ranks
do not establish a physically sensible energy, kinetic rates or time evolution.
The solver lacks species-threshold handling and requires a starting guess. Its
reaction lists cite standard literature but were not re-verified against the
primary texts in this task. Independent validation is pending. Read
[the formal spec](NSLANG_SPEC.md) and [contract](NSLANG_CONTRACT.md).
