"""Invalid numerical nodes must never become certified zero likelihoods."""
import numpy as np
import pytest

from nslike.eos_marginal import Branch, MassPopulation, log_marginal
from nslike.guard import _SUP, _UNS, _ZERO, DepthErrorModel, integrate


def combine(t=(0.,), d=(np.nan,), c=(_SUP,), env=(-np.inf,)):
    return integrate(t, d, c, env, DepthErrorModel.generic(-2., -8.), -2.)


@pytest.mark.parametrize("kw", [
    {"t": (np.inf,)}, {"t": (np.nan,)},
    {"t": (-np.inf,), "d": (-20.,), "c": (_UNS,), "env": (np.nan,)},
    {"c": (99,)}, {"c": (.5,)}, {"d": (np.nan, np.nan)},
    {"t": (), "d": (), "c": (), "env": ()},
])
def test_invalid_nodes_raise(kw):
    with pytest.raises(ValueError):
        combine(**kw)


def test_infinite_callable_cannot_become_exact_zero():
    b = Branch(np.array([1., 2.]), np.array([12., 12.]))
    with pytest.raises(ValueError):
        log_marginal([b], lambda m, r: np.full_like(m, np.inf),
                     MassPopulation(dm=.1), return_diagnostics=True)


def test_exact_zero_and_unknown_support_remain_distinct():
    ev = combine(t=(-np.inf,), c=(_ZERO,))
    assert ev.certified and np.isneginf(ev.log_l_upper)
    ev = combine(t=(-np.inf,), d=(-20.,), c=(_UNS,), env=(np.inf,))
    assert not ev.certified and ev.status == "floor" and np.isposinf(ev.log_l_upper)


def test_constant_exact_likelihood_normalizes_mass_prior():
    b = Branch(np.array([1., 2.]), np.array([12., 12.]))
    ev = log_marginal([b], lambda m, r: np.full_like(m, np.log(3.)),
                      MassPopulation(dm=.01), return_diagnostics=True)
    assert ev.certified and ev.log_l == pytest.approx(np.log(3.), abs=2e-15)
