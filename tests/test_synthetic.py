"""Fast synthetic tests (no downloads)."""
import sys
from pathlib import Path

import numpy as np
import pytest


from nslike.combine import DoubleCountingError, check_independent  # noqa: E402
from nslike.datasets import REGISTRY  # noqa: E402
from nslike.eos_marginal import Branch, MassPopulation, log_marginal  # noqa: E402
from nslike.kde import GridKDE2D  # noqa: E402
from nslike.mr import MRLikelihood  # noqa: E402
from nslike.priors import FlatMR, UniformCompactnessUniformMass, UniformInverseCompactness  # noqa: E402
from nslike.validation import SyntheticAnalysis, draw_posterior, exact_log_ratio, straight_curve  # noqa: E402


def test_kde_normalization_and_binning_error():
    rng = np.random.default_rng(1)
    x = rng.multivariate_normal([1.4, 12.0], [[0.01, 0.03], [0.03, 1.0]], 100000)
    k = GridKDE2D(x)
    assert abs(k.grid_mass - 1) < 1e-3
    pts = rng.multivariate_normal([1.4, 12.0], [[0.01, 0.03], [0.03, 1.0]], 200)
    diff = k.logpdf(pts) - k.logpdf_direct(pts, max_samples=100000)
    assert np.max(np.abs(diff)) < 2e-3


def test_kde_recovers_gaussian_density_in_bulk():
    rng = np.random.default_rng(2)
    cov = np.array([[0.004, 0.01], [0.01, 0.8]])
    x = rng.multivariate_normal([2.0, 12.5], cov, 400000)
    k = GridKDE2D(x)
    pts = np.array([[2.0, 12.5], [2.03, 12.9], [1.96, 12.0]])
    d = pts - [2.0, 12.5]
    exact = -0.5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(cov), d) - np.log(2 * np.pi * np.sqrt(np.linalg.det(cov)))
    assert np.max(np.abs(k.logpdf(pts) - exact)) < 0.03  # smoothing bias at Scott bandwidth


@pytest.mark.parametrize("prior", [FlatMR(m_lo=0.5), UniformInverseCompactness(),
                                   UniformCompactnessUniformMass(c_lo=0.1, c_hi=0.35, m_lo=0.8, m_hi=2.4)])
def test_injection_recovery_bulk_ratio(prior):
    ana = SyntheticAnalysis()
    m, r = draw_posterior(ana, prior, 200000, seed=3)
    like = MRLikelihood("synthetic", m, r, None, prior)
    a, b = straight_curve(11.8), straight_curve(12.6)
    exact = exact_log_ratio(ana, a, b)
    got = log_marginal(a, like) - log_marginal(b, like)
    assert abs(got - exact) < 0.05, (got, exact)


def test_not_dividing_prior_is_biased_control():
    ana = SyntheticAnalysis(mu_r=11.0)
    prior = UniformCompactnessUniformMass(c_lo=0.1, c_hi=0.35, m_lo=0.8, m_hi=2.4)
    m, r = draw_posterior(ana, prior, 200000, seed=4)
    a, b = straight_curve(10.4), straight_curve(11.8)
    exact = exact_log_ratio(ana, a, b)
    biased = MRLikelihood("no-division", m, r, None, FlatMR(m_lo=0.5, compactness_min=0.0, log_g_lo=0, log_g_hi=99))
    good = MRLikelihood("division", m, r, None, prior)
    lm = lambda c, lk: log_marginal(c, lk, on_floor="value")   # estimator-accuracy control (v0.3: explicit)
    err_biased = abs(lm(a, biased) - lm(b, biased) - exact)
    err_good = abs(lm(a, good) - lm(b, good) - exact)
    assert err_good < 0.05 and err_biased > 3 * err_good


def test_branch_averaging_for_twins():
    flat = lambda m, r: np.where(r < 11.0, 0.0, -np.inf)  # only small-radius configurations allowed
    one = [Branch(np.array([1.0, 2.0]), np.array([12.0, 12.0]))]
    twins = one + [Branch(np.array([1.0, 2.0]), np.array([10.0, 10.0]))]
    assert log_marginal(one, flat) == -np.inf
    assert np.isclose(log_marginal(twins, flat, MassPopulation(occam=False)), np.log(0.5 * 1.0), atol=1e-3)


def test_occam_factor():
    flat = lambda m, r: np.zeros_like(m)
    c = [Branch(np.array([1.0, 2.0]), np.array([12.0, 12.0]))]
    assert np.isclose(log_marginal(c, flat, MassPopulation(occam=True)), 0.0, atol=1e-6)
    assert np.isclose(log_marginal(c, flat, MassPopulation(occam=False)), 0.0, atol=1e-6)
    c2 = [Branch(np.array([1.0, 3.0]), np.array([12.0, 12.0]))]
    assert np.isclose(log_marginal(c2, flat, MassPopulation(occam=False)), np.log(2.0), atol=1e-6)


def test_double_counting_guard():
    with pytest.raises(DoubleCountingError):
        check_independent([REGISTRY["J0614_Mauviard2025"], REGISTRY["J0614_Miller2026_NICERonly"]])
    check_independent([REGISTRY["J0740_Salmi2024"], REGISTRY["J0030_Miller2019_3spot"],
                       REGISTRY["J0437_Choudhury2024"], REGISTRY["J0614_Mauviard2025"]])


def test_registry_entries_are_complete():
    for d in REGISTRY.values():
        assert d.group and d.source_url.startswith("https://") and d.prior is not None and d.published_r


def test_overlap_guard_v02_radio_and_gw():
    from nslike.datasets import MEASUREMENTS
    with pytest.raises(DoubleCountingError):   # radio mass already inside the NICER product
        check_independent([REGISTRY["J0740_Salmi2024"], MEASUREMENTS["J0740_radio_Fonseca2021"]])
    with pytest.raises(DoubleCountingError):   # two analyses of the same GW strain
        check_independent([MEASUREMENTS["GW170817_GWTC1"], MEASUREMENTS["GW170817_PRX2019_properties"]])
    with pytest.raises(DoubleCountingError):   # J0614 radio mass inside both J0614 products
        check_independent([REGISTRY["J0614_Miller2026_NICERonly"], MEASUREMENTS["J0614_radio_MeerKAT"]])
    check_independent([REGISTRY["J0740_Salmi2024"], REGISTRY["J0030_Miller2019_3spot"], REGISTRY["J0437_Choudhury2024"],
                       REGISTRY["J0614_Mauviard2025"], MEASUREMENTS["GW170817_GWTC1"]])
    for d in REGISTRY.values():
        assert d.uses, d.id


def test_nicer_depth_guard_flags_far_curves():
    from nslike.guard import TailLikelihoodError
    ana = SyntheticAnalysis()
    m, r = draw_posterior(ana, FlatMR(m_lo=0.5), 100000, seed=9)
    like = MRLikelihood("synthetic", m, r, None, FlatMR(m_lo=0.5))
    bulk = log_marginal(straight_curve(11.8), like, return_diagnostics=True)
    # v0.3: status from integrated bounds (n = 1e5 uses the 2e4 calibration class): bounded, never 'floor'
    assert bulk.status in ("valid", "tail") and bulk.unsupported_share < 0.01
    far = straight_curve(17.5, slope=0.0)
    assert log_marginal(far, like, return_diagnostics=True).status == "floor"
    with pytest.raises(TailLikelihoodError):
        log_marginal(far, like)
