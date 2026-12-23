"""Post-audit regression tests (2026-11-01) for Codex PR #75 findings F01, F02 and F05.

Each test reproduces the audit's counterexample (or an equivalent exact fixture) and checks the corrected behavior.
Reference values are computed here *independently* of nslike (own Lambda-tilde formula in eta, own chirp-mass
relation, scipy.integrate.quad instead of the production trapezoid) wherever the production value is compared.
The baseline (pre-fix) values are recorded in historical research source
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

from nslike.combine import DoubleCountingError, JointLikelihood, check_independent, relation  # noqa: E402
from nslike.datasets import MEASUREMENTS, REGISTRY, Measurement  # noqa: E402
from nslike.eos_marginal import Branch, BranchPrior, MassPopulation, log_marginal  # noqa: E402
from nslike.guard import DepthErrorModel  # noqa: E402
from nslike.gw import GWTidalLikelihood, prior_lt_given_q  # noqa: E402
from nslike.mr import MRLikelihood  # noqa: E402
from nslike.priors import FlatMR  # noqa: E402
from nslike.validation import SyntheticAnalysis, draw_posterior, straight_curve  # noqa: E402

MC = 1.186


# ---------------------------------------------------------------- independent reference (no nslike imports used)
def ref_masses(mc, q):
    m1 = mc * (1 + q) ** 0.2 * q ** -0.6
    return m1, q * m1


def ref_lt(q, l1, l2):
    """Favata 2014 Eq. 5 in eta (independent of nslike.gw.lambda_tilde's a(q), b(q) form)."""
    eta = q / (1 + q) ** 2
    d = np.sqrt(max(1 - 4 * eta, 0.0))
    return 8 / 13 * ((1 + 7 * eta - 31 * eta ** 2) * (l1 + l2) + d * (1 + 9 * eta - 11 * eta ** 2) * (l1 - l2))


def ref_gw_log_l(branches, lt0, sig, m_lo, m_max, weights=None):
    """Exact branch-pair mixture: int dq sum_{b1,b2} w_b1(m1) w_b2(m2) N(Lt_{b1b2}; lt0, sig) / (m_max - m_lo)^2.

    branches: list of (m_min, m_max, Lambda(m) callable); weights: relative occupation per branch (None = equal)."""
    w = np.ones(len(branches)) if weights is None else np.asarray(weights, float)

    def wb(m):
        cov = np.array([lo <= m <= hi for lo, hi, _ in branches], float) * w
        return cov / cov.sum() if cov.sum() > 0 else cov

    def f(q):
        m1, m2 = ref_masses(MC, q)
        if m2 < m_lo or m1 > m_max:
            return 0.0
        w1, w2 = wb(m1), wb(m2)
        tot = 0.0
        for i, (_, _, li) in enumerate(branches):
            for j, (_, _, lj) in enumerate(branches):
                if w1[i] > 0 and w2[j] > 0:
                    tot += w1[i] * w2[j] * np.exp(-0.5 * ((ref_lt(q, li(m1), lj(m2)) - lt0) / sig) ** 2)
        return tot
    brk = sorted({lo for lo, _, _ in branches} | {hi for _, hi, _ in branches})
    pts = []
    for mb in brk:   # q where m1 or m2 crosses a branch edge (integrand discontinuities)
        for which in (0, 1):
            g = lambda q: ref_masses(MC, q)[which] - mb
            qq = np.linspace(0.4, 1.0, 2001)
            v = np.array([g(x) for x in qq])
            idx = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
            pts += [0.5 * (qq[i] + qq[i + 1]) for i in idx]
    val, _ = quad(f, 0.4, 1.0, points=sorted(set(pts)) or None, limit=400, epsabs=0, epsrel=1e-10)
    return float(np.log(val) - 2 * np.log(m_max - m_lo))


class ExactGW(GWTidalLikelihood):
    """Exact synthetic tidal posterior p(q, Lt | D) = N(Lt; lt0, sig) pi(Lt | q): no KDE, no estimator error."""
    lt0, sig = 500.0, 30.0

    def __post_init__(self):
        pass

    @property
    def log_peak(self):
        return 0.0

    @property
    def error_model(self):
        return DepthErrorModel.generic(-np.inf, -np.inf, err_valid=0.0, err_tail=0.0)

    def log_post(self, q, lt):
        with np.errstate(divide="ignore"):
            return -0.5 * ((lt - self.lt0) / self.sig) ** 2 + np.log(prior_lt_given_q(lt, q))


def const_branch(m_lo, m_hi, lam, n=50):
    m = np.linspace(m_lo, m_hi, n)
    return Branch(m, np.full(n, 12.0)), np.full(n, float(lam))


# ---------------------------------------------------------------- F01
def test_f01_codex_counterexample_bias_removed():
    """compare.py key gw_twins: v0.2 gave -2.077977218 vs exact -4.357071596 (+2.279 nats)."""
    gw = ExactGW(np.array([]), np.array([]), MC)
    b, lam1 = const_branch(1.0, 2.5, 100.0, 2)
    _, lam2 = const_branch(1.0, 2.5, 900.0, 2)
    ev = gw.evaluate([b, b], [lam1, lam2], n_q=10001)
    assert abs(ev.log_l - (-4.357071596)) < 1e-6          # the audit's exact trapezoid value
    ref = ref_gw_log_l([(1.0, 2.5, lambda m: 100.0), (1.0, 2.5, lambda m: 900.0)], 500, 30, 1.0, 2.5)
    assert abs(ev.log_l - ref) < 0.01                     # independent adaptive quadrature
    assert abs(ev.log_l - (-2.077977218)) > 2.0           # the v0.2 mean-star value is gone


def test_f01_single_branch_regression():
    gw = ExactGW(np.array([]), np.array([]), MC)
    m = np.linspace(1.0, 2.2, 300)
    lam = 400 * (m / 1.4) ** -6
    ev = gw.evaluate([Branch(m, np.full_like(m, 12.0))], [lam], n_q=4001)
    ref = ref_gw_log_l([(1.0, 2.2, lambda x: float(np.exp(np.interp(x, m, np.log(lam)))))], 500, 30, 1.0, 2.2)
    assert abs(ev.log_l - ref) < 0.01 and ev.status == "valid"


@pytest.mark.parametrize("weights", [None, (1.0, 0.0), (0.0, 1.0), (0.7, 0.3)])
def test_f01_overlapping_twins_unequal_occupation(weights):
    """Twin branches on overlapping mass support with very different Lambda (strong density discontinuity)."""
    gw = ExactGW(np.array([]), np.array([]), MC)
    b1, l1 = const_branch(1.0, 1.9, 600.0)
    b2, l2 = const_branch(1.2, 2.1, 80.0)
    bp = BranchPrior() if weights is None else BranchPrior("weights", weights)
    ev = gw.evaluate([b1, b2], [l1, l2], n_q=8001, branch_prior=bp)
    br = [(1.0, 1.9, lambda m: 600.0), (1.2, 2.1, lambda m: 80.0)]
    use_w = weights
    if weights is not None and min(weights) == 0:
        br = [br[int(np.argmax(weights))]]
        use_w = None
    ref = ref_gw_log_l(br, 500, 30, 1.0, 2.1, use_w)
    assert abs(ev.log_l - ref) < 0.01, (weights, ev.log_l, ref)


def test_f01_disjoint_branch_supports_and_equal_mass_limit():
    gw = ExactGW(np.array([]), np.array([]), MC)
    b1, l1 = const_branch(1.0, 1.36, 520.0)
    b2, l2 = const_branch(1.36, 2.0, 300.0)   # meet at 1.36: the equal-mass binary (m1 = m2 = 1.362) straddles them
    ev = gw.evaluate([b1, b2], [l1, l2], n_q=12001)
    ref = ref_gw_log_l([(1.0, 1.36, lambda m: 520.0), (1.36, 2.0, lambda m: 300.0)], 500, 30, 1.0, 2.0)
    assert abs(ev.log_l - ref) < 0.01


def test_f01_four_pair_injection_against_mean_star():
    """Four distinct (b1, b2) combinations matter; averaging Lambda first is visibly wrong here."""
    gw = ExactGW(np.array([]), np.array([]), MC)
    b, la = const_branch(1.0, 2.4, 150.0)
    _, lb = const_branch(1.0, 2.4, 850.0)
    ev = gw.evaluate([b, b], [la, lb], n_q=8001)
    ref = ref_gw_log_l([(1.0, 2.4, lambda m: 150.0), (1.0, 2.4, lambda m: 850.0)], 500, 30, 1.0, 2.4)
    mean_star = ref_gw_log_l([(1.0, 2.4, lambda m: 500.0)], 500, 30, 1.0, 2.4)
    assert abs(ev.log_l - ref) < 0.01 and abs(mean_star - ref) > 1.0


def test_f01_nicer_branch_prior_normalized():
    """Single-star marginal: the branch prior sums to one at each mass; weights (1, 0) equal the first branch alone."""
    ana = SyntheticAnalysis()
    b1 = Branch(np.linspace(1.0, 1.8, 100), np.linspace(12.5, 12.0, 100))
    b2 = Branch(np.linspace(1.3, 2.0, 100), np.linspace(10.5, 10.2, 100))
    pop = MassPopulation(dm=0.0005)
    only1 = log_marginal([b1, b2], ana.loglike, pop, branch_prior=BranchPrior("weights", (1.0, 0.0)))
    alone = log_marginal([b1], ana.loglike, MassPopulation(dm=0.0005))
    # same integrand; only the Occam normalization differs ((2.0 - 1) vs (1.8 - 1)) under 'interval'
    assert abs(only1 - (alone + np.log(0.8) - np.log(1.0))) < 1e-6   # grids differ (end points 2.0 vs 1.8)
    eq = log_marginal([b1, b2], ana.loglike, pop)
    f = lambda m, b: np.exp(ana.loglike(m, np.interp(m, b.m, b.r)))
    def mix(m):
        cov = [b for b in (b1, b2) if b.m.min() <= m <= b.m.max()]
        return sum(f(m, b) for b in cov) / len(cov) if cov else 0.0
    ref = np.log(quad(mix, 1.0, 2.0, points=[1.3, 1.8], limit=200)[0])
    assert abs(eq - ref) < 1e-4


# ---------------------------------------------------------------- F02
class NarrowBulkWideTail:
    """tail-mass-probe.py: log density 0 on |m - 1.5| < 1e-4, -3 elsewhere on [1, 2]; max depth 0."""
    depth_valid, depth_floor = -2.0, -8.0

    def __call__(self, m, r):
        return np.where(abs(m - 1.5) < 0.0001, 0.0, -3.0)

    def depth(self, m, r):
        return float(np.max(self(m, r)))


def test_f02_codex_tail_mass_probe_not_valid():
    ev = log_marginal([Branch(np.array([1.0, 2.0]), np.array([12.0, 12.0]))], NarrowBulkWideTail(),
                      MassPopulation(dm=0.00002), return_diagnostics=True)
    assert ev.status != "valid"            # v0.2: 'valid' with depth 0
    assert ev.deep_share > 0.99            # ~99.6% of the bound comes from nodes below the valid depth
    exact = np.log(0.0002 + 0.9998 * np.exp(-3.0))
    assert ev.log_l_lower <= exact <= ev.log_l_upper


def test_f02_disconnected_support_and_interval_covers_truth():
    class TwoIslands(NarrowBulkWideTail):
        def __call__(self, m, r):
            return np.where((abs(m - 1.2) < 0.01) | (abs(m - 1.8) < 0.01), 0.0, -12.0)
    ev = log_marginal([Branch(np.array([1.0, 2.0]), np.array([12.0, 12.0]))], TwoIslands(),
                      MassPopulation(dm=0.0001), return_diagnostics=True)
    exact = np.log(0.04 + 0.96 * np.exp(-12.0))
    assert ev.log_l_lower <= exact <= ev.log_l_upper
    assert ev.status in ("valid", "tail", "floor")


def test_f02_prior_jacobian_amplified_tail_is_counted():
    """The share is computed on the likelihood integrand (posterior / prior), not on the posterior: a tiny prior in
    the tail can make shallow-posterior points dominate the integral."""
    class Amplified(NarrowBulkWideTail):
        def __call__(self, m, r):
            post = np.where(abs(m - 1.5) < 0.05, 0.0, -3.0)
            prior = np.where(abs(m - 1.5) < 0.05, 0.0, -6.0)       # prior 400x smaller in the tail
            return post - prior

        def depth(self, m, r):
            return float(np.max(np.where(abs(m - 1.5) < 0.05, 0.0, -3.0)))
    ev = log_marginal([Branch(np.array([1.0, 2.0]), np.array([12.0, 12.0]))], Amplified(),
                      MassPopulation(dm=0.0005), return_diagnostics=True)
    assert ev.status != "valid" and ev.deep_share > 0.9


def test_f02_real_kde_bulk_valid_far_floor_and_interval():
    ana = SyntheticAnalysis(rho=0.0)
    m, r = draw_posterior(ana, FlatMR(m_lo=0.5), 200000, seed=9)
    like = MRLikelihood("synthetic", m, r, None, FlatMR(m_lo=0.5))
    pop = MassPopulation(m_lo=1.0)
    bulk = log_marginal(straight_curve(11.8), like, pop, return_diagnostics=True)
    far = log_marginal(straight_curve(17.5, slope=0.0), like, pop, return_diagnostics=True)
    assert far.status == "floor"
    exact = log_marginal(straight_curve(11.8), ana.loglike, pop)
    off = bulk.detail["peak_offset"]
    assert bulk.log_l_lower - off <= exact <= bulk.log_l_upper + off
    assert bulk.status in ("valid", "tail") and np.isfinite(bulk.log_l_upper)


# ---------------------------------------------------------------- F05
def test_f05_duplicates_and_dependencies_rejected():
    gw = MEASUREMENTS["GW170817_GWTC1"]
    with pytest.raises(DoubleCountingError, match="identical"):
        check_independent([gw, gw])                                        # adversarial.py duplicate_measurement
    with pytest.raises(DoubleCountingError, match="identical"):
        check_independent([REGISTRY["J0030_Miller2019_3spot"]] * 2)        # repeated NICER product
    with pytest.raises(DoubleCountingError):
        check_independent([gw, MEASUREMENTS["GW170817_PRX2019_properties"]])   # distinct IDs, same strain
    with pytest.raises(DoubleCountingError, match="conditional|shared"):
        check_independent([REGISTRY["J0740_Salmi2024"], MEASUREMENTS["J0740_radio_Fonseca2021"]])
    copy = Measurement("GW170817_reanalysis_X", "gravitational wave", ("strain:LIGO-Virgo:GW170817",), "same strain")
    with pytest.raises(DoubleCountingError, match="shared"):
        check_independent([gw, copy])
    undeclared = Measurement("mystery", "radio mass", (), "no uses")
    with pytest.raises(DoubleCountingError, match="declares no"):
        check_independent([undeclared])
    assert relation(REGISTRY["J0614_Mauviard2025"], REGISTRY["J0614_Miller2026_NICERonly"]) == "alternative"


def test_f05_independent_observations_pass_and_joint_rejects_shared_likelihood():
    check_independent([REGISTRY["J0740_Salmi2024"], REGISTRY["J0030_Miller2019_3spot"],
                       REGISTRY["J0437_Choudhury2024"], REGISTRY["J0614_Mauviard2025"], MEASUREMENTS["GW170817_GWTC1"]])
    ana = SyntheticAnalysis()
    m, r = draw_posterior(ana, FlatMR(m_lo=0.5), 20000, seed=1)
    lk = MRLikelihood("J0030_Miller2019_3spot", m, r, None, FlatMR(m_lo=0.5))
    with pytest.raises(DoubleCountingError):
        JointLikelihood([REGISTRY["J0030_Miller2019_3spot"], REGISTRY["J0740_Salmi2024"]], [lk, lk])
