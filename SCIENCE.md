# Scientific guide

The purpose is reusable, inspectable cold-EOS and relativistic stellar numerics.
The software does not identify a neutron-star core composition. EOS model error,
representation/interpolation error, integration error and observational uncertainty
are different quantities; tightening an ODE tolerance addresses only one of them.

## Equations and algorithm

Use G=c=1 internally with length in km. The API accepts P and epsilon in
MeV fm^-3, converts using nsunits, and returns stellar mass in solar masses.
The dimensionless pseudo-enthalpy is h=integral dP/(epsilon+P).

- dr/dh = -r(r-2m)/(m+4*pi*r^3*P)
- dm/dh = 4*pi*r^2*epsilon*dr/dh
- C=M/R; Lambda=2*k2/(3*C^5)
- At a Maxwell jump: y_outer-y_inner=-4*pi*r^3*Delta_epsilon/(m+4*pi*r^3*P)
- At a self-bound surface the same jump uses P=0 and Delta_epsilon=epsilon_surface.
- Slow rotation integrates Hartle frame dragging and matches I=J/Omega.

Regular center expansions seed DOP853 integration; phases are integrated
separately and tidal jumps applied at interfaces. Numerical state and causal
screens apply at sampled stages, not as continuum proofs. Branch scanning
refines a pressure grid and reports incomplete/open-ended sequences explicitly.
Static positive dM/dPc is a rapid-conversion criterion; slow phase conversion
requires its separate radial boundary conditions. Radial shooting uses the
barotropic equilibrium adiabatic index and does not prove spectral completeness.

```mermaid
flowchart LR
  A[EOS plus units and provenance] --> B[Domain and state checks]
  B --> C[Regular center expansion]
  C --> D[Enthalpy integration per phase]
  D --> E[Interface and surface matching]
  E --> F[Mass radius tides and slow rotation]
  F --> G[Refinement and independent comparisons]
```

## Worked synthetic examples

```python
import numpy as np
from nseos import TabulatedEOS, hybrid_css, piecewise_polytrope
from nsstruct import solve_star
from nsstruct.profiles import profile_layers
n = np.geomspace(0.001, 1., 100)
p = 100*n*n
base = TabulatedEOS(n, p, 939*n+p)  # synthetic Gamma=2 cold model
star = solve_star(base, 10.)
hybrid = hybrid_css(base, 0.3, 0.2, 1/3)
transition_star = solve_star(hybrid, 30.)
layers = profile_layers(hybrid, 30., n_per_layer=100)
pp = piecewise_polytrope(34.384, 3.005, 2.988, 2.851)
pp_star = solve_star(pp, min(100., 0.9*pp.p_max))
```

No example has calibrated microscopic input. For caller-owned tables, verify
source permissions, columns, units, first-law consistency and supported domain
before construction. No table is downloaded implicitly. For numerical uncertainty,
repeat with tighter rtol and finer tables, compare M/R/Lambda/I separately, and
report the residual floor instead of interpreting rtol as a global error bound.

## Experimental scope and scientific limits

nslike/nsinfer/nslab and single-phase JSON interchange are included experimentally.
Read docs/CAPABILITIES.md and docs/DATA.md for assumptions, units and input rights.
KDE stability is not an accuracy bound; the old certificate remains withdrawn.
Evidence guards require independent outer-integration references but cannot verify
caller declarations. No calibrated microscopic matter model or observed-star
composition conclusion is supplied. Cooling, crust/microphysics, QFT and visualization
remain deferred companions under the prior release boundary. Formal identities,
API stability and numerical agreement cannot replace physical validation.
