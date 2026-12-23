"""nslike — shared, tested neutron-star observational likelihoods.

Turns released posterior samples into EOS-independent likelihoods by dividing out each analysis's
non-data sampling prior, then evaluates the marginal likelihood of an EOS curve (stable M–R branches)
under a declared mass population. Observation groups prevent multiplying analyses of the same photons.

Validated scope (see README): NICER-type (M, R) posteriors whose EOS curves pass through the posterior bulk.
Tail ratios and gravitational-wave tidal likelihoods are outside the validated scope of version 0.1.
"""
from .datasets import REGISTRY, Dataset
from .eos_marginal import Branch, MassPopulation, log_marginal
from .combine import DoubleCountingError, JointLikelihood
from .kde import GridKDE2D
from .mr import MRLikelihood

__all__ = ["REGISTRY", "Dataset", "Branch", "MassPopulation", "log_marginal", "DoubleCountingError",
           "JointLikelihood", "GridKDE2D", "MRLikelihood"]
__version__ = "0.1.0"

# Curated distribution API; generated without modifying kernels.
__all__ = ['REGISTRY', 'Dataset', 'Branch', 'MassPopulation', 'log_marginal', 'DoubleCountingError', 'JointLikelihood', 'GridKDE2D', 'MRLikelihood']
__api_stability__ = {'REGISTRY': 'experimental', 'Dataset': 'experimental', 'Branch': 'experimental', 'MassPopulation': 'experimental', 'log_marginal': 'experimental', 'DoubleCountingError': 'experimental', 'JointLikelihood': 'experimental', 'GridKDE2D': 'experimental', 'MRLikelihood': 'experimental'}
