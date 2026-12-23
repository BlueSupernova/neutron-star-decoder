"""Synthetic experimental inference/laboratory example, no observed-star inference."""
import numpy as np
from nslab import GaussianConstraint
from nsinfer import IntegrationReference, guarded_log_evidence
constraint = GaussianConstraint("synthetic scalar", 0., 1., "arbitrary", "manufactured example")
print("synthetic log likelihood:", constraint.loglike(0.))
x = np.random.default_rng(0).normal(size=20000)
ref = IntegrationReference(float(np.log(1/np.sqrt(2))), 0., "analytic", "E[exp(-x^2/2)] for x~N(0,1)")
result = guarded_log_evidence(-0.5*x*x, np.full(x.size, "valid"), certifications="exact", integration_reference=ref)
print("synthetic log evidence:", result["log_z"], "accepted:", result["accepted"])
