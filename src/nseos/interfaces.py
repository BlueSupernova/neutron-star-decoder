"""Typed cold EOS contract; scientific validity is a separate check."""
from typing import Protocol

class ColdEOS(Protocol):
    """Numerical cold barotrope; meeting this interface does not admit physical inference.

    P/epsilon: MeV fm^-3; h: dimensionless integral dP/(epsilon+P).
    eval returns (P, epsilon, d epsilon/dP), the last dimensionless.
    Stellar use requires the entire interval 0 <= h <= h_c <= h_max,
    0 < P_c <= p_max, and a consistent P=0 surface. A standalone high
    phase without a surface is insufficient. jumps are (h_t, P_t, delta_e)
    with continuous pressure and positive inner-minus-outer energy density.
    n_of_h returns fm^-3 or explicitly raises when composition is unavailable.
    p_causal_max, when supplied, bounds the connected causal domain.
    A caller's acausal_benchmark attribute carries no authorization.
    """
    label: str
    h_max: float
    p_max: float
    surface_eps: float
    jumps: list[tuple[float, float, float]]
    def eval(self, h: float) -> tuple[float, float, float]: ...
    def h_of_p(self, p: float) -> float: ...
    def n_of_h(self, h: float) -> float: ...

# Curated distribution API; generated without modifying kernels.
__all__ = ['ColdEOS']
__api_stability__ = {'ColdEOS': 'provisional'}
