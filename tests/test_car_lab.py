import numpy as np
import pytest
from nslab import GaussianConstraint, BandConstraint, HypernuclearSet


@pytest.mark.parametrize('sigma', [0., -1., np.nan, np.inf, True])
def test_bad_uncertainties(sigma):
    with pytest.raises(ValueError):
        GaussianConstraint('x', .2, sigma, 'fm', 'synthetic')


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_bad_predictions(value):
    with pytest.raises(ValueError):
        GaussianConstraint('x', .2, .1, 'fm', 'synthetic').loglike(value)
    hs = HypernuclearSet(np.array(['a']), np.array([1]), np.array([0]), np.array([1.]), np.array([.1]), np.array(['piK']))
    with pytest.raises(ValueError):
        hs.chi2([value])
    with pytest.raises(ValueError):
        hs.covariance({'piK': value})


@pytest.mark.parametrize('softness', [0., -1., np.nan, np.inf, True])
def test_bad_softness(softness):
    with pytest.raises(ValueError):
        BandConstraint('x', (1., 2.), (0., 0.), (1., 1.), 'MeV', 'synthetic', softness)


def test_shape_and_band_domain_inputs():
    hs = HypernuclearSet(np.array(['a']), np.array([1]), np.array([0]), np.array([1.]), np.array([.1]), np.array(['piK']))
    with pytest.raises(ValueError, match='prediction'):
        hs.chi2([[1.]])
    for lo, hi in (((1., 0.), (1., 1.)), ((0.,), (1., 1.))):
        with pytest.raises(ValueError):
            BandConstraint('x', (1., 2.), lo, hi, 'MeV', 'synthetic')
    with pytest.raises(ValueError, match='numerical range'):
        GaussianConstraint('x', 0., 1e-300, 'fm', 'synthetic').loglike(1e300)
