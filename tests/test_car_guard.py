"""CAR-04/09: original G2/G3/G4/G6 counterexamples, including exact controls."""
import numpy as np
import pytest
from nslike.guard import integrate, DepthErrorModel, _SUP, _UNS, _ZERO


def run(depth, cls, terms=None):
    return integrate(np.full(len(cls), -np.inf) if terms is None else terms,
                     np.array(depth), np.array(cls), np.full(len(cls), -np.inf),
                     DepthErrorModel.generic(-2., -8.), -2.)


@pytest.mark.parametrize('depth,cls', [([-1.], [_SUP]), ([-20.], [_UNS]), ([np.nan], [_UNS])])
def test_estimator_or_assumption_zero_never_exact(depth, cls):
    ev = run(depth, cls)
    assert ev.certification != 'exact'
    assert not ev.detail['exact_zero']


@pytest.mark.parametrize('cls', [[_SUP], [_ZERO]])
def test_exact_zeros_preserved(cls):
    assert run([np.nan], cls).certification == 'exact'


def test_identical_shapes_and_integer_classes_required():
    model = DepthErrorModel.generic(-2., -8.)
    with pytest.raises(ValueError, match='shape'):
        integrate(np.zeros((2, 3)), np.zeros((3, 2)), np.zeros((2, 3), int), np.zeros((2, 3)), model, -2.)
    for classes in (np.array([True]), np.array([0.])):
        with pytest.raises(ValueError, match='integer'):
            integrate(np.zeros(1), np.full(1, np.nan), classes, np.zeros(1), model, -2.)
