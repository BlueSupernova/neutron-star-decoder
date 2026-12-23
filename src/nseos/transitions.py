"""nseos transitions entry points; original APIs and implementations retained."""
from . import PhaseChain, Composite, hybrid_css, from_table
__all__ = ['PhaseChain', 'Composite', 'hybrid_css', 'from_table']

# Curated distribution API; generated without modifying kernels.
__all__ = ['PhaseChain', 'Composite', 'hybrid_css', 'from_table']
__api_stability__ = {'PhaseChain': 'provisional', 'Composite': 'provisional', 'hybrid_css': 'provisional', 'from_table': 'provisional'}
