"""Acceptance tests for NSLang v0.1 (contract: historical research source)."""
from __future__ import annotations

from pathlib import Path

import pytest
import sympy as sp

from nslang import DimensionError, NSLangError, compile_model, dim_of, load, parse_dim
from nslang.reactions import Network
from nslang.units import DENSITY, ENERGY, ENERGY_DENSITY, HBARC, LENGTH, ONE

MODELS = Path(__file__).resolve().parents[1] / "models"
DEMO = (MODELS / "npemu_demo.nsl").read_text()


# ---- units: the typing rules ----------------------------------------------------------------------------------------

def test_parse_dim_named_and_composite():
    assert parse_dim("MeV") == ENERGY
    assert parse_dim("fm^-3") == DENSITY
    assert parse_dim("MeV/fm^3") == ENERGY_DENSITY
    assert parse_dim("MeV*fm") == HBARC
    assert parse_dim("1") == ONE


def test_sum_of_unlike_dimensions_is_rejected():
    e, n = sp.symbols("e n", positive=True)
    with pytest.raises(DimensionError):
        dim_of(e + n, {e: ENERGY, n: DENSITY})


def test_fractional_power_and_hbarc_give_fermi_momentum_in_mev():
    n, hc = sp.symbols("n hbarc", positive=True)
    kf = hc * (3 * sp.pi ** 2 * n) ** sp.Rational(1, 3)
    assert dim_of(kf, {n: DENSITY, hc: HBARC}) == ENERGY
    assert dim_of(kf / hc, {n: DENSITY, hc: HBARC}) == LENGTH ** -1


def test_transcendental_argument_must_be_dimensionless():
    x = sp.Symbol("x", positive=True)
    with pytest.raises(DimensionError):
        dim_of(sp.exp(x), {x: ENERGY})
    assert dim_of(sp.exp(x / x), {x: ENERGY}) == ONE


def test_derivative_divides_dimensions():
    eps, n = sp.symbols("eps n", positive=True)
    f = sp.Function("f")(n)
    ctx = {n: DENSITY, f: ENERGY_DENSITY}
    assert dim_of(sp.Derivative(f, n), ctx) == ENERGY


def test_unknown_symbol_fails_closed():
    with pytest.raises(DimensionError):
        dim_of(sp.Symbol("mystery"), {})


# ---- reactions: conservation, ranks, observability -------------------------------------------------------------------

def test_database_networks_conserve_every_charge():
    nets, _ = load()
    for name, net in nets.items():
        assert net.check() == [], name


def test_conservation_violation_is_caught():
    nets, _ = load()
    good = nets["npemu"]
    bad = Network(name="bad", species=good.species,
                  reactions={"no_antineutrino": {"class": "leptonic", "in": ["n"], "out": ["p", "e"]}})
    errors = bad.check()
    assert any("Le" in e for e in errors)


@pytest.mark.parametrize("net,dirs,hier", [
    ("npemu", 2, {"strong": 0, "strong+nonleptonic": 0, "all": 2}),
    ("hyperonic", 6, {"strong": 3, "strong+nonleptonic": 4, "all": 6}),
    ("quark", 3, {"strong": 0, "strong+nonleptonic": 1, "all": 3}),
])
def test_composition_directions_and_hierarchy(net, dirs, hier):
    nets, _ = load()
    n = nets[net]
    assert n.composition_directions() == dirs
    assert n.hierarchy() == hier


def test_observability_neutrino_count_is_blind_and_charged_leptons_see_npemu():
    nets, obs = load()
    npemu, hyp = nets["npemu"], nets["hyperonic"]
    assert npemu.hidden_directions(obs["neutrino_count"]["rule"])[0] == 2
    assert npemu.hidden_directions(obs["charged_lepton_production"]["rule"])[0] == 0
    assert hyp.hidden_directions(obs["charged_lepton_production"]["rule"])[0] == 4
    assert hyp.hidden_directions(obs["strangeness_change"]["rule"])[0] == 5


# ---- ir: the model language ------------------------------------------------------------------------------------------

def test_demo_model_compiles_and_types_derived_quantities():
    m = compile_model(DEMO)
    assert m.name == "npemu_demo"
    assert len(m.equilibrium_conditions()) == 2          # electron and muon beta equilibrium


def test_demo_equilibrium_matches_independent_closed_form():
    """x_p from the NSLang model against the hand-derived condition mu_e = mu_mu = 4 S(n) delta (parabolic nucleons).

    Reference numbers come from historical research source (beta_equilibrium), which is an
    independent implementation; they are frozen here so the test does not import review code.
    """
    m = compile_model(DEMO)
    ref = {0.16: 0.04617750131, 0.32: 0.08386632781, 0.48: 0.11771356923, 0.80: 0.17047010477}
    for nB, xp in ref.items():
        sol = m.solve_equilibrium(nB, dict(n=0.9 * nB, p=0.06 * nB, e=0.04 * nB, mu=0.02 * nB))
        assert sol["p"] / nB == pytest.approx(xp, rel=1e-7)
        assert sol["p"] == pytest.approx(sol["e"] + sol["mu"], rel=1e-9)


@pytest.mark.parametrize("old,new,err", [
    ("energy nB*mN", "energy nB + nB*mN", DimensionError),                       # density added to energy density
    ("define esym : MeV", "define esym : MeV/fm^3", DimensionError),             # declared unit disagrees
    ("define kfe : MeV = hbarc*", "define kfe : MeV = ", DimensionError),        # forgot hbar c
    ("asinh(kfmu/m_mu)", "asinh(kfmu)", DimensionError),                        # dimensional function argument
    ("esym*delta**2", "esym*delta**2*zeta", NSLangError),                       # undeclared symbol
    ("network npemu", "network nope", NSLangError),                             # unknown network
    ("assert complete", "assert causal", NSLangError),                          # unchecked assert refused
])
def test_ill_typed_models_are_rejected(old, new, err):
    assert old in DEMO
    with pytest.raises(err):
        compile_model(DEMO.replace(old, new))



def test_assert_complete_fails_for_an_incomplete_network(monkeypatch):
    """npemu plus Lambda and Sigma- linked only by Sigma- p -> Lambda n: 4 composition directions, reaction rank 3."""
    import nslang.ir as ir
    nets, obs = load()
    full, hyp = nets["npemu"], nets["hyperonic"]
    partial = Network(name="partial", species=full.species,
                      reactions=dict(full.reactions) | {"Sigmap_Lambdan": hyp.reactions["Sigmap_Lambdan"]})
    assert partial.check() == []
    assert partial.composition_directions() == 4 and partial.hierarchy()["all"] == 3
    monkeypatch.setattr(ir, "load", lambda: ({"partial": partial}, obs))
    text = """model partial_demo
network partial
param m = 939.0 MeV
param me = 0.511 MeV
param mmu = 105.66 MeV
energy m*(n_n + n_p + n_Lambda + n_Sigmam) + me*n_e + mmu*n_mu
assert complete
"""
    with pytest.raises(NSLangError, match="assert complete failed"):
        compile_model(text)
    compile_model(text.replace("assert complete\n", ""))   # without the assert the model compiles


# ---- adversarial regression tests (PR #393 integration review, 2026-12-18) -------------------------------------------
# Each case must be refused. Before the hardening, the first group passed because sympy simplified the expression
# before it was typed, and the species group passed because a density absent from the energy has mu = 0, which the
# compiler accepted as a dimension-polymorphic zero.

@pytest.mark.parametrize("old,new", [
    ("energy nB*mN", "energy nB - nB + nB*mN"),                                 # density cancels out of a sum
    ("energy nB*mN", "energy n_e - n_e + nB*mN"),                               # same with a species density
    ("define u : 1 = (nB - n0)/(3*n0)", "define u : 1 = (nB - n0)/(3*n0) + mN - mN"),   # MeV hidden in a ratio
    ("asinh(kfmu/m_mu)", "asinh(kfmu/m_mu + kfmu - kfmu)"),                     # dimensionful term cancels in asinh
    ("define esym : MeV = S0 + L*u", "define esym : MeV = S0 + L*u*nB/nB + n0 - n0"),   # x/x and n - n together
    ("define delta : 1 = (n_n - n_p)/nB", "define delta : 1 = (n_n - n_n)"),    # a density that simplifies to 0
])
def test_cancellation_cannot_hide_a_dimension_error(old, new):
    assert old in DEMO
    with pytest.raises(DimensionError):
        compile_model(DEMO.replace(old, new))


def test_written_form_with_correct_cancellation_still_compiles():
    """x/x of a dimensionful x is dimensionless as written, so honest cancellations are not refused."""
    compile_model(DEMO.replace("define u : 1 = (nB - n0)/(3*n0)", "define u : 1 = (nB - n0)/(3*n0) * (mN/mN)"))
    compile_model(DEMO.replace("energy nB*mN", "energy 0 + nB*mN"))          # a literal 0 takes its siblings' type


@pytest.mark.parametrize("old,new", [
    (" + eps_mu\n", "\n"),                                                     # muon density absent: mu_mu = 0
    (" + eps_e + eps_mu\n", "\n"),                                             # both leptons absent
    (" + eps_mu\n", " + eps_mu - eps_mu\n"),                                   # muon term written, then cancelled
])
def test_unconstrained_particle_appearance_is_refused(old, new):
    assert old in DEMO
    with pytest.raises(NSLangError, match="do not enter the energy"):
        compile_model(DEMO.replace(old, new))


def test_absent_species_is_allowed_only_when_declared():
    """'absent mu' removes the muon and every reaction with it; the npe network is then complete with 1 direction."""
    text = DEMO.replace("network npemu\n", "network npemu\nabsent mu\n")
    text = text.replace("define kfmu : MeV = hbarc*(3*pi**2*n_mu)**(1/3)\n", "")
    text = text.replace("define Emu : MeV = sqrt(kfmu**2 + m_mu**2)\n", "")
    text = "\n".join(l for l in text.splitlines() if not l.startswith("define eps_mu"))
    text = text.replace(" + eps_mu", "")
    m = compile_model(text)
    assert m.absent == {"mu"} and "mu" not in m.network.material
    assert m.network.composition_directions() == 1 and len(m.equilibrium_conditions()) == 1
    with pytest.raises(NSLangError):                                             # a declared-absent density is undeclared
        compile_model(DEMO.replace("network npemu\n", "network npemu\nabsent mu\n"))
    with pytest.raises(NSLangError, match="directly after"):                    # absent must precede declarations
        compile_model(DEMO.replace("assert complete", "absent mu\nassert complete"))
    with pytest.raises(NSLangError, match="material species"):
        compile_model(DEMO.replace("network npemu\n", "network npemu\nabsent Lambda\n"))


@pytest.mark.parametrize("old,new,match", [
    ("param L = 50.0 MeV", "param n_e = 50.0 MeV", "already declared"),        # shadows a density
    ("param L = 50.0 MeV", "param hbarc = 50.0 MeV", "reserved"),              # shadows hbar c
    ("param L = 50.0 MeV", "param pi = 3.0 1", "reserved"),                    # shadows pi
    ("param L = 50.0 MeV", "param sqrt = 1.0 1", "reserved"),                  # shadows a function
    ("param L = 50.0 MeV", "param lambda = 1.0 1", "reserved"),                # Python keyword
    ("param L = 50.0 MeV", "param L = 50.0 MeV\nparam L = 60.0 MeV", "already declared"),   # redeclared param
    ("define u : 1", "define mN : 1", "already declared"),                     # define shadows a param
    ("model npemu_demo", "model npemu_demo\nmodel again", "only once"),
    ("assert complete", "energy nB*mN\nassert complete", "only once"),
    ("param L = 50.0 MeV", "param L = 5.0.0 MeV", "not a number"),
])
def test_names_cannot_be_shadowed_or_redeclared(old, new, match):
    assert old in DEMO
    with pytest.raises(NSLangError, match=match):
        compile_model(DEMO.replace(old, new, 1))


def test_float_literal_with_exponent_is_not_an_undeclared_symbol():
    compile_model(DEMO.replace("param E0 = -16.0 MeV", "param E0 = -1.6e1 MeV")
                  .replace("define esym : MeV = S0 + L*u", "define esym : MeV = S0 + 1e0*L*u"))
