"""Deterministic conditional bag-model star; no physical calibration implied."""
from nseos import SelfBound
from nsstruct import solve_star
star = solve_star(SelfBound(145.0), 100.0)
print(f"M={star.mass:.8f} Msun; R={star.radius:.8f} km; Lambda={star.love_lambda:.8f}")
print(f"physical_validated={star.physical_validated}")
