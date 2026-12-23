"""Legacy stability diagnostics never certify accuracy, including on Gaussian controls."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from nslike.certify import certify
from nslike.eos_marginal import Branch, MassPopulation, log_marginal
from nslike.mr import MRLikelihood


class _FlatPrior:
    def logpdf(self, m, r):
        return np.zeros(np.broadcast(m, r).shape)

    def log_density_formula(self, m, r):
        return self.logpdf(m, r)


def _arc_logl(samples, radius, bw, centre=(1.5, 12.0)):
    like = MRLikelihood("fixture", samples[:, 0], samples[:, 1], None, _FlatPrior(), bw_scale=bw)
    mm = np.linspace(centre[0] - 0.3, centre[0] + 0.3, 1501)
    rr = centre[1] + np.sqrt(np.maximum(radius**2 - (mm - centre[0]) ** 2, 0.0))
    return float(log_marginal([Branch(mm, rr)], like, MassPopulation(m_lo=centre[0] - 0.3, dm=0.0004)))


def test_thin_annulus_is_refused():
    # Codex PR #78 F02 geometry (ring radius 1, width 0.012); smaller n keeps the test fast.
    rng = np.random.default_rng(81871)
    n = 8001
    th, rad = rng.uniform(0, 2 * np.pi, n), rng.normal(1, 0.012, n)
    s = np.c_[1.5 + rad * np.cos(th), 12 + rad * np.sin(th)]

    def ev(idx, bw):
        x = s[idx]
        return {"dlogL_r0.90_vs_r1.00": _arc_logl(x, 0.90, bw) - _arc_logl(x, 1.00, bw)}
    c = certify(ev, n, budget=100.0, n_boot=3, seed=1)["dlogL_r0.90_vs_r1.00"]   # refused even at a huge budget
    exact = float(norm.logpdf(0.90, 1, 0.012) - norm.logpdf(1.00, 1, 0.012)) - np.log(0.90)
    assert abs(c.value - exact) > 5.0          # the KDE answer is badly wrong here
    assert not c.accepted and not c.converged  # refused by the convergence test, not by the budget


def test_gaussian_stability_control_does_not_certify_accuracy():
    rng = np.random.default_rng(7)
    n = 20000
    s = np.c_[rng.normal(1.5, 0.15, n), rng.normal(12.0, 0.8, n)]

    def line(r0):
        mm = np.linspace(1.35, 1.65, 301)
        return Branch(mm, np.full_like(mm, r0))

    def ev(idx, bw):
        like = MRLikelihood("gauss", s[idx, 0], s[idx, 1], None, _FlatPrior(), bw_scale=bw)
        pop = MassPopulation(m_lo=1.35, dm=0.002)
        return {"dlogL_R12.8_vs_R12.0": float(log_marginal([line(12.8)], like, pop) - log_marginal([line(12.0)], like, pop))}
    c = certify(ev, n, budget=0.2, n_boot=5, seed=2)["dlogL_R12.8_vs_R12.0"]
    exact = float(norm.logpdf(12.8, 12.0, 0.8) - norm.logpdf(12.0, 12.0, 0.8))   # mass marginal cancels
    assert not c.accepted and c.converged
    assert c.certification == "uncertified"
    assert abs(c.value - exact) <= c.half_width


def test_no_accuracy_upgrade_even_for_constant_product():
    c = certify(lambda idx, bw: {'constant': 1.0}, 20, .1, n_boot=3,
                support_ok={'constant': True})['constant']
    assert c.empirical_stable and not c.accepted and c.certification == 'uncertified'
    import pytest
    with pytest.raises(ValueError):
        certify(lambda idx, bw: {'constant': 1.0}, 20, float('nan'))


def test_gwtc1_loader_rejects_unpinned_bytes_before_parsing(tmp_path):
    from nslike.gw import load_gwtc1, open_gwtc1_verified
    import pytest
    p = tmp_path / 'corrupt.hdf5'
    p.write_bytes(b'not the pinned data')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        load_gwtc1(str(p))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        with open_gwtc1_verified(str(p)):
            pytest.fail('must not parse unverified input')
