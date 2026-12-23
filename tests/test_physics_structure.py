"""Stellar structure against an independent solver, closed forms, theorems and a published table.

No expected value here was produced by the package. ``tests/mutants.py`` lists the deliberate errors these tests catch.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import reference_solver
from scipy.optimize import brentq, minimize_scalar

import nsstruct
from nseos import Incompressible, SelfBound, TabulatedEOS, from_table, hybrid_css, piecewise_polytrope
from nsstruct import branches, i_love_fit, love_k2, max_mass, profile, sequence, solve_star, stable_branches
from nsstruct.profiles import profile_layers
from nsstruct.radial import background, fundamental_mode, lowest_mode_bound, shoot
from nsunits import GM_SUN_KM, M_SUN_G

M_B, K_POLY = 939.0, 250.0            # analytic matter: P = K n^2, eps = M_B n + P, so mu = M_B at the surface
FIELDS = ("mass", "radius", "love_lambda", "inertia")


def analytic_table(n_lo=1e-7, n_hi=1.5, rows=900):
    n = np.geomspace(n_lo, n_hi, rows)
    return TabulatedEOS(n, K_POLY * n**2, M_B * n + K_POLY * n**2)


def analytic_eps(p):
    p = max(p, 1e-300)
    return M_B * np.sqrt(p / K_POLY) + p, 0.5 * M_B / np.sqrt(K_POLY * p) + 1


@pytest.mark.parametrize("pc", [30.0, 300.0])
def test_self_bound_star_matches_independent_solver(pc):
    e0 = 4 * 145.0**4 / 197.3269804**3
    ref = reference_solver.star([lambda p: (e0 + 3 * p, 3.0)], pc)
    got = solve_star(SelfBound(145.0), pc)
    for f in FIELDS:
        assert getattr(got, f) == pytest.approx(ref[f], rel=1e-7), f


@pytest.mark.parametrize("transition", [False, True])
def test_table_and_hybrid_star_match_independent_solver(transition):
    low, pc = analytic_table(), 150.0
    if transition:
        n_t, jump, cs2 = 0.35, 0.5, 0.6
        p_t = K_POLY * n_t**2
        e_in = (M_B * n_t + p_t) * (1 + jump)
        ref = reference_solver.star([lambda p: (e_in + (p - p_t) / cs2, 1 / cs2), analytic_eps], pc, [p_t])
        got = solve_star(hybrid_css(low, n_t, jump, cs2), pc)
    else:
        ref, got = reference_solver.star([analytic_eps], pc), solve_star(low, pc)
    for f in FIELDS:
        assert getattr(got, f) == pytest.approx(ref[f], rel=2e-3), f


def test_uniform_star_is_the_schwarzschild_interior_solution():
    e0, pc = 500.0, 100.0
    root = (e0 + pc) / (e0 + 3 * pc)                          # sqrt(1 - 2M/R)
    assert solve_star(Incompressible(e0), pc).compactness == pytest.approx((1 - root**2) / 2, rel=1e-8)
    eos = Incompressible(e0)
    eos.n_of_h = lambda h: 0.16                               # profile needs some baryon density; not used below
    pr = profile(eos, pc)
    assert pr.exp_phi[-1] == pytest.approx(root, rel=1e-7)
    assert pr.exp_phi[0] == pytest.approx((3 * root - 1) / 2, rel=1e-3)      # redshift factor at the center


def test_newtonian_limits():
    s = solve_star(Incompressible(500.0), 0.05)
    assert s.k2 == pytest.approx(0.75, abs=0.003)
    assert s.inertia == pytest.approx(0.4 * s.mass * M_SUN_G * (s.radius * 1e5) ** 2, rel=0.002)
    for c in (1e-10, 1e-7, 1e-5):
        for y in (-1.0, 0.5, 1.3):
            assert love_k2(c, y) == pytest.approx((2 - y) / (2 * (y + 3)), rel=1e-3)


def test_layer_moments_of_inertia_add_up_to_the_total():
    eos = analytic_table()
    h = eos.h_of_p(20.0)
    s = solve_star(eos, 150.0, layers={"outer": (0.0, h), "inner": (h, 10.0)})
    assert min(s.layer_inertia.values()) > 0
    assert sum(s.layer_inertia.values()) == pytest.approx(s.inertia, rel=1e-7)


def test_mass_and_baryon_number_change_together_along_a_sequence():
    """dM = mu_surface sqrt(1 - 2M/R) dN for cold catalyzed stars (Harrison, Thorne, Wakano & Wheeler 1965)."""
    eos = analytic_table()
    a, b = (profile_layers(eos, pc, n_per_layer=4000) for pc in (100.0, 101.0))
    msun_mev = 1.3271244e26 / 6.67430e-8 * 2.99792458e10**2 / 1.602176634e-6
    dn = b.baryon_number() - a.baryon_number()
    redshift = np.sqrt(1 - (a.mass / a.radius + b.mass / b.radius) * GM_SUN_KM)
    assert (b.mass - a.mass) * msun_mev == pytest.approx(M_B * redshift * dn, rel=0.02)


def test_layered_profile_keeps_the_phase_interface():
    eos = hybrid_css(analytic_table(), 0.35, 0.5, 0.6)
    pr, s = profile_layers(eos, 150.0), solve_star(eos, 150.0)
    face = pr.interfaces[0]
    assert len(pr.layers) == 2 and face["p"] == pytest.approx(K_POLY * 0.35**2, rel=1e-4)
    assert face["eps_inner"] / face["eps_outer"] == pytest.approx(1.5, rel=1e-6)
    assert pr.layers[0].eps[-1] == pytest.approx(face["eps_inner"], rel=1e-6)
    assert (pr.mass, pr.radius) == pytest.approx((s.mass, s.radius), rel=1e-6)


# Read, Lackey, Owen & Friedman 2009 (PRD 79, 124032; arXiv:0812.2163), Table III. The table lists the value for each
# tabulated EOS and the percentage error of the fit, so the fitted model's value is value * (1 + error/100).
READ_2009 = {"SLy": ((34.384, 3.005, 2.988, 2.851), (2.049, 0.02), (1.288, -0.08), (11.736, -0.21)),
             "MS1": ((34.858, 3.224, 3.033, 1.325), (2.767, -0.54), (1.944, -0.09), (14.918, 0.06))}


@pytest.mark.parametrize("name", list(READ_2009))
def test_published_piecewise_polytrope_fits(name):
    params, *published = READ_2009[name]
    m_max, i_1338, r_14 = (v * (1 + pct / 100) for v, pct in published)
    eos = piecewise_polytrope(*params, acausal_benchmark=True)

    def at(lp):
        return solve_star(eos, float(np.exp(lp)))
    top = minimize_scalar(lambda lp: -at(lp).mass, bounds=(np.log(150), np.log(3000)), method="bounded",
                          options={"xatol": 1e-3}).x

    def of_mass(m):
        return at(brentq(lambda lp: at(lp).mass - m, np.log(20), top, xtol=1e-5))
    assert at(top).mass == pytest.approx(m_max, rel=1e-3)
    assert of_mass(1.4).radius == pytest.approx(r_14, rel=1e-3)
    assert of_mass(1.338).inertia / 1e45 == pytest.approx(i_1338, rel=3e-3)


def test_i_love_relation_describes_nucleonic_stars():
    """The Yagi-Yunes fit is quoted as good to about 1% for nucleonic matter."""
    eos = piecewise_polytrope(34.384, 3.005, 2.988, 2.851)
    for pc in (60.0, 200.0):
        s = solve_star(eos, pc)
        assert s.inertia_bar == pytest.approx(i_love_fit(s.love_lambda), rel=0.02)


def test_maxwell_plateau_in_a_table_becomes_an_explicit_jump():
    n_t, jump, cs2 = 0.35, 0.5, 0.6
    p_t, e_t = K_POLY * n_t**2, M_B * n_t + K_POLY * n_t**2
    mu_t, e_in = (e_t + p_t) / n_t, e_t * (1 + jump)
    n_low = np.geomspace(1e-7, n_t, 700)
    e_mix = np.linspace(e_t, e_in, 6)[1:]
    p_high = np.geomspace(p_t * 1.001, 900.0, 500)
    e_high = e_in + (p_high - p_t) / cs2
    # above the transition mu = mu_t exp(h - h_t) with h - h_t = ln[(eps+P)/(eps+P)_t] / (1 + 1/cs2)
    mu_high = mu_t * ((e_high + p_high) / (e_in + p_t)) ** (1 / (1 + 1 / cs2))
    n = np.r_[n_low, (e_mix + p_t) / mu_t, (e_high + p_high) / mu_high]
    p = np.r_[K_POLY * n_low**2, np.full(5, p_t), p_high]
    e = np.r_[M_B * n_low + K_POLY * n_low**2, e_mix, e_high]
    chain = from_table(n, p, e)
    assert len(chain.jumps) == 1 and chain.jumps[0][2] == pytest.approx(e_in - e_t, rel=1e-6)
    a, b = solve_star(chain, 150.0), solve_star(hybrid_css(analytic_table(), n_t, jump, cs2), 150.0)
    for f in FIELDS:
        assert getattr(a, f) == pytest.approx(getattr(b, f), rel=2e-3), f


# ---- sequences and the branch census ---------------------------------------------------------------------------------

def two_branches(eos, pc, **kw):
    """A made-up M(P_c) with maxima 2.0 at P_c = 100 and 2.2 at P_c = 1000, and a minimum between them."""
    x = np.log10(pc)
    mass = np.interp(x, [0, 1, 2, 2.4, 3, 4], [0.1, 1.0, 2.0, 1.5, 2.2, 1.0])
    return SimpleNamespace(pc=pc, mass=float(mass), radius=12.0 - x)


@pytest.fixture
def toy_census(monkeypatch):
    monkeypatch.setattr(branches, "solve_star", two_branches)
    monkeypatch.setattr(nsstruct, "solve_star", two_branches)
    return SimpleNamespace(p_max=9000.0, jumps=[])


def test_census_finds_both_branches_and_reports_an_ambiguous_mass(toy_census):
    seq = branches.scan(toy_census, 2.0, 3500.0, n=60)
    assert seq.complete and len(seq.branches) == 2
    assert [round(float(np.exp(lp))) for lp, _ in seq.maxima] == pytest.approx([100, 1000], rel=0.01)
    assert [m for _, m in seq.maxima] == pytest.approx([2.0, 2.2], abs=2e-3)
    assert [m for _, m in seq.minima] == pytest.approx([1.5], abs=2e-3)
    with pytest.raises(branches.AmbiguousMassError):
        seq.star_of_mass(1.8)
    assert seq.star_of_mass(1.8, branch=1).pc > 250 > seq.star_of_mass(1.8, branch=0).pc
    assert max_mass(toy_census, 2.0, 3500.0).mass == pytest.approx(2.2, abs=2e-3)


def test_census_with_failed_stars_is_incomplete(toy_census, monkeypatch):
    def failing(eos, pc, **kw):
        if 400 < pc < 600:
            raise RuntimeError("integration failed")
        return two_branches(eos, pc)
    monkeypatch.setattr(branches, "solve_star", failing)
    seq = branches.scan(toy_census, 2.0, 3500.0, n=60)
    assert not seq.complete and seq.failures
    assert not any(np.exp(b.lnpc_lo) < 400 and np.exp(b.lnpc_hi) > 600 for b in seq.branches)
    with pytest.raises(branches.IncompleteCensusError):
        max_mass(toy_census, 2.0, 3500.0)


@pytest.mark.parametrize("lo,hi", [(200.0, 100.0), (0.0, 100.0), (-1.0, 100.0), (float("nan"), 100.0), (100.0, 100.0),
                                   (5000.0, None)])
def test_census_rejects_an_empty_pressure_range(lo, hi):
    with pytest.raises(ValueError):
        branches.scan(SelfBound(145.0), lo, hi, n=8)


def test_stable_branches_are_the_rising_segments():
    pcs = [10.0, 40.0, 90.0, 130.0, 200.0, 300.0, 700.0, 2000.0]
    stars = [two_branches(None, pc) for pc in pcs]
    assert [[s.pc for s in b] for b in stable_branches(stars)] == [[10.0, 40.0, 90.0], [300.0, 700.0]]
    with pytest.raises(ValueError, match="increasing"):
        stable_branches(stars[::-1])


def test_failed_stars_are_reported_and_never_bridged(monkeypatch):
    bag, real, pcs = SelfBound(145.0), solve_star, [20.0, 60.0, 90.0, 150.0, 300.0, 450.0]

    def failing(eos, pc, **kw):
        if 100 < pc < 400:
            raise RuntimeError("integration failed")
        return real(eos, pc, **kw)
    monkeypatch.setattr(nsstruct, "solve_star", failing)
    with pytest.warns(RuntimeWarning, match="2 of 6 stars failed"):
        stars = sequence(bag, pcs)
    assert [pc for pc, _ in stars.failures] == [150.0, 300.0] and "integration failed" in stars.failures[0][1]
    assert stars[-1].mass > stars[-2].mass                    # joining across the gap would look stable ...
    assert real(bag, 451.0).mass < real(bag, 450.0).mass      # ... although the last star is unstable
    assert [[s.pc for s in b] for b in stable_branches(stars)] == [[20.0, 60.0, 90.0]]


# ---- radial modes ----------------------------------------------------------------------------------------------------

def mass_rises(eos, pc):
    return solve_star(eos, pc * 1.001, rtol=1e-10).mass > solve_star(eos, pc * 0.999, rtol=1e-10).mass


@pytest.mark.parametrize("pc", [100.0, 280.0, 305.0, 500.0, 700.0, 1300.0, 2500.0])
def test_fundamental_mode_is_unstable_exactly_where_mass_falls(pc):
    """Turning-point theorem. From P_c = 700 the old search returned the first overtone as a stable mode."""
    r = fundamental_mode(SelfBound(145.0), pc, n_steps=1200)
    assert (r.omega2_km > 0) == mass_rises(SelfBound(145.0), pc)
    assert r.n_nodes == 0 and np.isfinite(r.freq_hz) == (r.omega2_km > 0)


def test_phase_conversion_speed_decides_stability():
    """Behind a strong transition the mass falls: unstable if the phases convert quickly, stable if they do not
    (Pereira, Flores & Lugones 2018)."""
    eos = hybrid_css(analytic_table(), 0.35, 1.8, 1 / 3)
    pc = K_POLY * 0.35**2 * 1.3
    assert not mass_rises(eos, pc)
    assert fundamental_mode(eos, pc, "rapid", n_steps=1200).omega2_km < 0
    assert fundamental_mode(eos, pc, "slow", n_steps=1200).omega2_km > 0


def test_no_mode_lies_below_the_proven_bound():
    for eos, pc in ((SelfBound(145.0), 2500.0), (hybrid_css(analytic_table(), 0.35, 1.8, 1 / 3), 60.0)):
        bg = background(eos, pc, n_steps=1200)
        s0 = lowest_mode_bound(bg)
        for conversion in ("rapid", "slow"):
            v, xi, nodes = shoot(bg, np.linspace(6 * s0, s0, 40), conversion)
            assert (v < 0).all() and (xi > 0).all() and not nodes.any()


def test_a_search_that_starts_above_the_lowest_mode_is_refused():
    with pytest.raises(ValueError, match="lower mode"):
        fundamental_mode(SelfBound(145.0), 900.0, s_lo=0.0, n_steps=1200)
    with pytest.raises(ValueError, match="s_lo < s_hi"):
        fundamental_mode(SelfBound(145.0), 900.0, s_lo=1.0, n_steps=1200)
