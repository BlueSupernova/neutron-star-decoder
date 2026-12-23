"""EOS, units, laboratory, gravitational-wave, inference and NSLang formulas against closed forms, CODATA and published
values, plus the guards that refuse bad input. ``tests/mutants.py`` lists the deliberate errors these tests catch."""
import copy
import pickle
import warnings

import numpy as np
import pytest
import sympy as sp
from scipy import constants as codata
from scipy.integrate import quad

import nscheck
import nseos
import nsinfer
import nslab
import nsunits
from nseos import (AcausalEOSError, Incompressible, MissingCrustWarning, SelfBound, TabulatedEOS, consistency_report,
                   hybrid_css, piecewise_polytrope, read_compose_cold)
from nseos.registry import ProhibitedCombination, check_combination
from nslang import NSLangError, compile_model
from nslike.gw import lambda_tilde, prior_lt_given_q
from nsstruct import solve_star

MEV = codata.electron_volt * 1e6
DEMO = """model demo
network npemu
param mN = 938.9 MeV
param a = 200.0 MeV*fm^3
define nB : fm^-3 = n_n + n_p
define kfe : MeV = hbarc*(3*pi**2*n_e)**(1/3)
define kfm : MeV = hbarc*(3*pi**2*n_mu)**(1/3)
energy nB*mN + a*nB**2/2 + a*(n_n - n_p)**2/4 + kfe*n_e*3/4 + kfm*n_mu*3/4
"""


def polytrope(n_lo=1e-6, k=250.0, m=939.0):
    n = np.geomspace(n_lo, 1.2, 500)
    return n, k * n**2, m * n + k * n**2


# ---- units -----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name,value,rel", [
    ("G_CGS", codata.G * 1e3, 1e-6),
    ("C_CGS", codata.c * 100, 1e-12),
    ("K_B_MEV", codata.k / MEV, 1e-9),
    ("HBARC_MEV_FM", codata.hbar * codata.c / MEV * 1e15, 1e-9),
    ("HBAR_MEV_S", codata.hbar / MEV, 1e-9),
    ("ALPHA_EM", codata.fine_structure, 1e-8),
    ("G_F_MEV2", codata.physical_constants["Fermi coupling constant"][0] * 1e-6, 1e-6),
    ("M_E_MEV", codata.m_e * codata.c**2 / MEV, 1e-7),
    ("M_P_MEV", codata.m_p * codata.c**2 / MEV, 1e-7),
    ("M_N_MEV", codata.m_n * codata.c**2 / MEV, 1e-7),
    ("M_U_MEV", codata.atomic_mass * codata.c**2 / MEV, 1e-7),
    ("MEVFM3_TO_KM2", MEV * 1e45 * codata.G / codata.c**4 * 1e6, 1e-6),
])
def test_constants_match_scipy_codata(name, value, rel):
    assert getattr(nsunits, name) == pytest.approx(value, rel=rel)


# ---- thermodynamics --------------------------------------------------------------------------------------------------

def test_symbolic_and_numerical_first_law():
    mu, m, a = sp.symbols("mu m a", positive=True)
    assert nscheck.energy_from_pressure(a * mu**4, mu) == 3 * a * mu**4                # massless gas: eps = 3P
    p = a * (mu**2 - m**2) ** 2
    assert sp.simplify(nscheck.first_law_mismatch(p, a * (3 * mu**4 - 2 * m**2 * mu**2 - m**4), mu)) == 0
    assert sp.simplify(nscheck.first_law_mismatch(p, 3 * p, mu)) != 0
    n, pr, e = polytrope()
    assert np.abs(nscheck.first_law_residual(n, pr, e)[1:-1]).max() < 1e-3
    assert np.abs(nscheck.first_law_residual(n, 2 * pr, e)).max() > 0.05


def test_consistency_report_accepts_good_and_rejects_bad_tables():
    n, p, e = polytrope(0.01)
    assert consistency_report(n, p, e)["passes"]
    assert not consistency_report(n, p, e * (1 + 0.03 * np.sin(20 * np.log(n))))["passes"]
    k = 30 * (n / 0.16) ** 3.5
    assert not consistency_report(n, k, 939 * n + k / 2.5)["passes"]                    # superluminal at high density


def test_piecewise_polytrope_is_continuous_causal_and_has_the_published_dividing_densities():
    g = (3.005, 2.988, 2.851)
    e = piecewise_polytrope(34.384, *g, n_points=4000)
    assert (np.diff(e.p) / np.diff(e.e)).max() <= 1.001
    rho = e.n * 1e39 * codata.atomic_mass * 1e3                                        # rest-mass density [g cm^-3]
    slope = np.gradient(np.log(e.p), np.log(rho))
    for lo, hi, want in ((14.45, 14.68, g[0]), (14.72, 14.98, g[1]), (15.02, 15.1, g[2]), (13.0, 13.9, 1.35692)):
        sel = (rho > 10**lo) & (rho < 10**hi)
        assert sel.sum() > 5 and np.allclose(slope[sel], want, atol=2e-3), want
    p1 = np.exp(np.interp(14.7 * np.log(10), np.log(rho), np.log(e.p)))
    assert p1 * MEV * 1e46 == pytest.approx(10**34.384, rel=1e-3)                       # P at rho_1 [dyn cm^-2]


def test_hybrid_transition_obeys_gibbs_conditions():
    n, p, e = polytrope()
    h = hybrid_css(TabulatedEOS(n, p, e), 0.4, 0.3, 0.8)
    lo, hi = h.h_t * (1 - 1e-9), h.h_t * (1 + 1e-9)
    mu = [(sum(h.eval(x)[:2])) / h.n_of_h(x) for x in (lo, hi)]
    assert h.eval(hi)[0] == pytest.approx(h.eval(lo)[0], rel=1e-6) and mu[1] == pytest.approx(mu[0], rel=1e-6)
    x = h.h_t + 0.2                                                                    # and d eps / d n = mu above it
    (n1, e1), (n2, e2) = ((h.n_of_h(y), h.eval(y)[1]) for y in (x - 1e-5, x + 1e-5))
    assert (e2 - e1) / (n2 - n1) == pytest.approx((e1 + h.eval(x - 1e-5)[0]) / n1, rel=1e-4)


@pytest.mark.parametrize("build", [lambda b: SelfBound(b), lambda b: Incompressible(b)])
@pytest.mark.parametrize("bad", [-145.0, 0.0, float("nan"), float("inf"), True, "145"])
def test_model_parameters_must_be_positive_numbers(build, bad):
    with pytest.raises(ValueError):
        build(bad)


def test_other_model_limits():
    with pytest.raises(ValueError, match="p_cap"):
        SelfBound(145.0, p_cap=-1.0)
    with pytest.raises(AcausalEOSError):
        SelfBound(145.0, cs2=1.2)


def test_table_without_crust_rows_warns():
    n, p, e = polytrope(0.3)
    with pytest.warns(MissingCrustWarning, match="first row"):
        TabulatedEOS(n, p, e)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TabulatedEOS(*polytrope())


def write_compose(folder, rows):
    (folder / "nb").write_text("1 3\n0.1\n0.2\n0.3\n")
    (folder / "th").write_text("939.565 938.272 1\n" + "\n".join(" ".join(map(str, r)) for r in rows) + "\n")
    return read_compose_cold(folder / "nb", folder / "th")


def compose_row(t, i, y=1):
    return [t, i, y, 0.5 * i, 0, 0, 0, 0, 0.7 * i, 0.01 * i]        # free energy (col 9) differs from energy (col 10)


def test_compose_reader_uses_the_documented_columns(tmp_path):
    n, p, e = write_compose(tmp_path, [compose_row(1, i) for i in (3, 1, 2)])
    assert np.allclose(n, [0.1, 0.2, 0.3]) and np.allclose(p, [0.05, 0.2, 0.45])
    assert np.allclose(e, 939.565 * n * (1 + 0.01 * np.array([1, 2, 3])))


@pytest.mark.parametrize("rows", [
    [compose_row(t, i) for t in (1, 2) for i in (1, 2, 3)],          # two temperatures
    [compose_row(1, i, y) for y in (1, 2) for i in (1, 2, 3)],       # two charge fractions
    [compose_row(1, 1), compose_row(1, 1), compose_row(1, 2)],       # repeated density
    [compose_row(1, 0), compose_row(1, 1), compose_row(1, 2)],       # index before the first density
])
def test_compose_reader_refuses_anything_but_one_cold_slice(tmp_path, rows):
    with pytest.raises(ValueError):
        write_compose(tmp_path, rows)


def test_diagnostic_wrapper_can_be_copied_and_sent_to_a_worker():
    eos = piecewise_polytrope(34.384, 3.005, 2.988, 2.851, acausal_benchmark=True)
    want = solve_star(eos, 100.0)
    for twin in (pickle.loads(pickle.dumps(eos)), copy.deepcopy(eos)):
        got = solve_star(twin, 100.0)
        assert got.mass == want.mass and got.diagnostic_reason == want.diagnostic_reason
    with pytest.raises(AttributeError):
        eos.no_such_attribute


def test_registry_refuses_inconsistent_models():
    assert check_combination("SLy4_DH2001", crust="SLy", composition_from="SLy4_DH2001") == []
    for args, kw, rule in ((("SLy4_DH2001",), dict(crust="BSk24"), "R1"), (("SLy4_DH2001",), dict(temperature_mev=10.0), "R2"),
                           (("PP_Read2009",), dict(composition_from="SLy4_DH2001"), "R3"), (("CSS_hybrid",), {}, "R6"),
                           (("SLy4_DH2001",), dict(n_max_fm3=9.0), "R7"), (("APR",), {}, "unregistered")):
        with pytest.raises(ProhibitedCombination, match=rule):
            check_combination(*args, **kw)


# ---- laboratory data -------------------------------------------------------------------------------------------------

def test_laboratory_likelihoods():
    # Adhikari et al. 2021, PRL 126, 172502: 0.283 +- 0.071 fm. Adhikari et al. 2022, PRL 129, 042501: 0.121 +- 0.026 +- 0.024
    prex, crex = nslab.PREX2_RSKIN_PB208, nslab.CREX_RSKIN_CA48
    assert (prex.value, prex.sigma, crex.value) == (0.283, 0.071, 0.121)
    assert crex.sigma == pytest.approx((0.026**2 + 0.024**2) ** 0.5)
    assert quad(lambda x: np.exp(prex.loglike(x)), -1, 2, points=[0.283])[0] == pytest.approx(1.0, rel=1e-8)
    assert prex.loglike(0.283) - prex.loglike(0.354) == pytest.approx(0.5, rel=1e-9)     # one sigma away
    band = nslab.BandConstraint("toy", (1, 2), (0.0, 1.0), (1.0, 2.0), "MeV", "synthetic")
    assert band.loglike([0.5, 1.5]) == pytest.approx(0.0, abs=1e-5) and band.loglike([1.5, 2.5]) < -5
    assert band.loglike([1.0, 2.0]) == pytest.approx(np.log(0.5), rel=1e-6)              # on the edge


def test_hypernuclear_class_offsets_are_fully_correlated():
    h = nslab.HypernuclearSet(np.array(["a", "b", "c"]), np.array([12, 16, 40]), np.zeros(3, int),
                              np.array([10.0, 12.0, 18.0]), np.array([0.1, 0.2, 0.3]), np.array(["piK", "piK", "eeK"]))
    want = np.array([[0.26, 0.25, 0], [0.25, 0.29, 0], [0, 0, 0.09]])
    assert np.allclose(h.covariance({"piK": 0.5}), want)
    shift = np.array([1.0, 1.0, 0.0])
    assert h.chi2(h.b + shift, {"piK": 0.5}) == pytest.approx(shift @ np.linalg.solve(want, shift))


# ---- gravitational waves and inference -------------------------------------------------------------------------------

@pytest.mark.parametrize("q", [0.55, 0.8, 1.0])
def test_tidal_prior_is_the_distribution_it_claims(q):
    assert lambda_tilde(q, 1.0, 1.0) == pytest.approx(16 / 13 * (1 + 12 * q + 12 * q**4 + q**5) / (1 + q) ** 5)
    top = float(lambda_tilde(q, 5000.0, 5000.0))
    assert quad(lambda x: float(prior_lt_given_q(x, q)), 0, top, limit=200)[0] == pytest.approx(1.0, rel=1e-6)
    rng = np.random.default_rng(1)
    draws = lambda_tilde(np.full(400_000, q), rng.uniform(0, 5000, 400_000), rng.uniform(0, 5000, 400_000))
    hist, edges = np.histogram(draws, bins=20, range=(0, top), density=True)
    assert np.allclose(hist, prior_lt_given_q(0.5 * (edges[1:] + edges[:-1]), np.full(20, q)), atol=0.03 * hist.max())


def test_effective_sample_size():
    assert nsinfer.kish_ess(np.ones(100)) == pytest.approx(100) and nsinfer.kish_ess(np.r_[1, 1, 0, 0]) == pytest.approx(2)
    assert nsinfer.kish_ess(1e-200 * np.r_[3, 1]) == pytest.approx(16 / 10)
    for bad in ([], [1, -1, 3], [1, np.nan], [0, 0]):
        with pytest.raises(ValueError):
            nsinfer.kish_ess(np.array(bad, float))


def test_sobol_indices_of_the_ishigami_function():
    a, b = 7.0, 0.1
    v1, v2, v13 = 0.5 * (1 + b * np.pi**4 / 5) ** 2, a**2 / 8, b**2 * np.pi**8 * (1 / 18 - 1 / 50)
    v = v1 + v2 + v13
    r = nsinfer.sobol_indices(lambda x: np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0]),
                              np.array([[-np.pi, np.pi]] * 3), n=100_000)
    assert np.allclose(r["S1"], [v1 / v, v2 / v, 0], atol=0.03)
    assert np.allclose(r["ST"], [(v1 + v13) / v, v2 / v, v13 / v], atol=0.03)


@pytest.mark.parametrize("pop", [nsinfer.FlatMassPopulation(1.0), nsinfer.TwoGaussianMassPopulation(0.6, 1.35, 0.1, 1.8, 0.2)])
def test_mass_populations_are_normalized_and_may_be_empty(pop):
    assert quad(lambda m: np.exp(float(pop.logpdf(m, 2.0))), 1.0, 2.0, points=[1.35, 1.8])[0] == pytest.approx(1, rel=1e-7)
    for m_max in (1.0, 0.8):
        assert np.isneginf(pop.logpdf(np.array([0.9, 1.0, 1.5]), m_max)).all()


def test_evidence_that_disagrees_with_its_reference_is_refused():
    x = (np.arange(20_000) + 0.5) / 20_000
    log_l, exact = -0.5 * ((x - 0.4) / 0.05) ** 2, float(np.log(0.05 * np.sqrt(2 * np.pi)))

    def run(value):
        ref = nsinfer.IntegrationReference(value, 0.0, "analytic", "Gaussian well inside the unit interval")
        return nsinfer.guarded_log_evidence(log_l, np.full(len(x), "valid"), n_boot=120, certifications="exact",
                                            integration_reference=ref)
    assert run(exact)["log_z"] == pytest.approx(exact, abs=1e-6)
    with pytest.raises(nsinfer.EvidenceGuardError):
        run(exact + 0.5)


def test_rank_statistics_and_emulator_recover_known_answers():
    rng = np.random.default_rng(1)
    assert nsinfer.sbc_uniformity(rng.integers(0, 101, 2000), 100) > 0.01
    assert nsinfer.sbc_uniformity(np.clip(rng.normal(70, 10, 2000).astype(int), 0, 100), 100) < 1e-6
    with pytest.raises(ValueError):
        nsinfer.sbc_uniformity(np.full(200, 1000), 99)
    x = np.linspace(0, 6, 30)[:, None]
    mean, _ = nsinfer.GPEmulator(x, np.sin(x[:, 0])).predict(np.linspace(0.5, 5.5, 50)[:, None])
    assert np.abs(mean - np.sin(np.linspace(0.5, 5.5, 50))).max() < 5e-3


# ---- NSLang ----------------------------------------------------------------------------------------------------------

def test_nslang_pressure_and_chemical_potentials_are_energy_derivatives():
    m = compile_model(DEMO)
    x = {"n": 0.2, "p": 0.03, "e": 0.02, "mu": 0.01}

    def value(expr, at):
        return float(m.numeric(expr).subs({m.densities[s]: v for s, v in at.items()}))
    energy, step = m.expanded_energy(), 1e-6
    for s, mu in m.chemical_potentials().items():
        up, down = ({**x, s: x[s] + d} for d in (step, -step))
        assert value(mu, x) == pytest.approx((value(energy, up) - value(energy, down)) / (2 * step), rel=1e-6), s
    # P = -dE/dV at fixed particle numbers: scale the volume of a unit cell
    cell = [v * value(energy, {s: n / v for s, n in x.items()}) for v in (1 - step, 1 + step)]
    assert value(m.pressure(), x) == pytest.approx(-(cell[1] - cell[0]) / (2 * step), rel=1e-5)


@pytest.mark.parametrize("expr", [
    "nB.__class__", "nB.name", "().__class__", "nB[0]", "'text'", "f'{nB}'", "[nB for nB in (1,)]", "(lambda: nB)()", "nB if 1 else 2",
    "nB > 1", "nB and 1", "sqrt(nB, evaluate=1)", "sqrt(*nB)", "__import__('os')", "eval('1')", "(nB := 2)", "nB ^ 2", "nB // 2",
    "nB % 2", "True*nB", "1j*nB", "sqrt", "sqrt()", "nB!", "9**9**9", "(9.0**99)**99", "1/0*nB", "nB**1000", "", "(" * 400 + "nB" + ")" * 400,
    "nB*" * 6000 + "1", "...", "nB;nB", "nB\\",
])
def test_nslang_accepts_arithmetic_only(expr):
    with pytest.raises(NSLangError):
        compile_model(DEMO.replace("energy nB*mN", f"energy ({expr})*mN" if expr else "energy (*mN"))


def test_every_public_module_lists_only_names_it_has():
    for module in (nseos, nsinfer, nslab, nsunits, nscheck):
        assert set(module.__all__) == set(module.__api_stability__) and all(hasattr(module, n) for n in module.__all__)
