"""nseos models entry points; original APIs and implementations retained."""
from . import EOS, TabulatedEOS, SelfBound, Incompressible, piecewise_polytrope
__all__ = ['EOS', 'TabulatedEOS', 'SelfBound', 'Incompressible', 'piecewise_polytrope']

# Curated distribution API; generated without modifying kernels.
__all__ = ['EOS', 'TabulatedEOS', 'SelfBound', 'Incompressible', 'piecewise_polytrope']
__api_stability__ = {'EOS': 'provisional', 'TabulatedEOS': 'provisional', 'SelfBound': 'provisional', 'Incompressible': 'experimental', 'piecewise_polytrope': 'provisional'}
