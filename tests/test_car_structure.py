import copy
import numpy as np
import pytest
from nseos import SelfBound, Incompressible, TabulatedEOS
from nsstruct import solve_star, profile, DiagnosticEOS
from nsstruct.profiles import profile_layers
from nsstruct.radial import background


@pytest.mark.parametrize('solver', [solve_star, profile, profile_layers, background])
def test_spoofed_benchmark_cannot_bypass(solver):
    n = np.geomspace(.01, 2., 400); p = 50*(n/.16)**3.2
    eos = TabulatedEOS(n, p, 939*n+p/2.2)
    eos.acausal_benchmark = True
    with pytest.raises(ValueError):
        solver(eos, .9*eos.p_max)


def test_diagnostic_results_are_marked_and_not_physically_validated():
    for e in (Incompressible(500.), DiagnosticEOS(SelfBound(145.), 'explicit synthetic diagnostic')):
        star = solve_star(e, 50.)
        assert star.diagnostic_reason and not star.physical_validated
    e = SelfBound(145.)
    assert solve_star(e, 50.).diagnostic_reason is None
    e.n_of_h = lambda h: .16
    for solver in (profile, profile_layers):
        result = solver(DiagnosticEOS(e, 'synthetic diagnostic'), 50.)
        assert result.diagnostic_reason and not result.physical_validated


@pytest.mark.parametrize('field,value', [('p_max', np.nan), ('h_max', 0.), ('surface_eps', -1.)])
def test_invalid_contract_rejected(field, value):
    eos = SelfBound(145.); setattr(eos, field, value)
    with pytest.raises(ValueError):
        solve_star(eos, 50.)


def test_clamping_and_interior_nonfinite_rejected():
    eos = SelfBound(145.)
    eos.h_of_p = lambda p: 0.
    with pytest.raises(ValueError):
        solve_star(eos, 50.)
    eos = SelfBound(145.)
    original = eos.eval
    eos.eval = lambda h: (np.nan, 100., 3.) if .03 < h < .04 else original(h)
    with pytest.raises(ValueError):
        solve_star(eos, 50.)


def test_missing_contract_and_diagnostic_radial_background():
    with pytest.raises(ValueError, match='ColdEOS'):
        solve_star(object(), 50.)
    bg = background(DiagnosticEOS(SelfBound(145.), 'radial synthetic check'), 50., n_steps=100)
    assert bg['diagnostic_reason'] and not bg['physical_validated']
