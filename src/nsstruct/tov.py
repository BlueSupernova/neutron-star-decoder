"""nsstruct tov entry points; original APIs and implementations retained."""
from . import Star, solve_star, sequence, max_mass, star_of_mass
__all__ = ['Star', 'solve_star', 'sequence', 'max_mass', 'star_of_mass']

# Curated distribution API; generated without modifying kernels.
__all__ = ['Star', 'solve_star', 'sequence', 'max_mass', 'star_of_mass']
__api_stability__ = {'Star': 'provisional', 'solve_star': 'provisional', 'sequence': 'provisional', 'max_mass': 'provisional', 'star_of_mass': 'provisional'}
