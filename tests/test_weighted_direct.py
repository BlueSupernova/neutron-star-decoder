"""Independent Gaussian-mixture reference for the weighted KDE validator."""
import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from nslike.kde import GridKDE2D


def test_all_sample_direct_reference_retains_unequal_weights():
    points=np.array([[0.,0.],[1.,0.],[0.,1.],[3.,3.]])
    weights=np.array([.65,.1,.2,.05])
    kde=GridKDE2D(points,weights,n_grid=128)
    query=np.array([[.1,.2],[1.,1.]])
    covariance=kde.h**2*(kde.chol@kde.chol.T)
    terms=np.array([multivariate_normal.logpdf(query,mean=x,cov=covariance)
                    for x in points])+np.log(weights)[:,None]
    reference=logsumexp(terms,axis=0)
    np.testing.assert_allclose(kde.logpdf_direct(query,max_samples=100),reference,rtol=0,atol=2e-14)


def test_subsample_reference_respects_weighted_measure_in_expectation():
    rng=np.random.default_rng(671)
    points=rng.normal(size=(200,2))
    weights=np.exp(3*points[:,0]);weights/=weights.sum()
    kde=GridKDE2D(points,weights,n_grid=128)
    query=np.array([[1.5,.1]])
    exact=np.exp(kde.logpdf_direct(query,max_samples=200))[0]
    estimates=[np.exp(kde.logpdf_direct(query,max_samples=50,seed=s))[0] for s in range(200)]
    # Density mean, not mean log density; weighted IID sampling is unbiased for
    # the mixture, whereas weighted sampling without replacement is not.
    assert np.mean(estimates)==pytest.approx(exact,rel=.04)
