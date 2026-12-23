"""nseos interpolation entry points; original APIs and implementations retained."""
from . import TabulatedEOS, read_compose_cold
__all__ = ['TabulatedEOS', 'read_compose_cold']

# Curated distribution API; generated without modifying kernels.
__all__ = ['TabulatedEOS', 'read_compose_cold']
__api_stability__ = {'TabulatedEOS': 'provisional', 'read_compose_cold': 'provisional'}
