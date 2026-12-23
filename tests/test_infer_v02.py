import numpy as np
import nsinfer
import pytest

from nsinfer import (EvidenceBudget, EvidenceGuardError, OutOfDistributionError, ValidatedEmulator,
                     guarded_log_evidence, run_sbc)


def test_guard_refuses_floor_and_tail_dominated_evidence():
    ll = np.array([-1.0, -1.2, -0.9, -696.0])
    # v0.3 (post-audit F03): a floor draw needs an upper bound; its share is computed from the bound, not from -696
    with pytest.raises(EvidenceGuardError, match="upper bound"):
        guarded_log_evidence(ll, np.array(["valid", "valid", "valid", "floor"]))
    # v0.4 (final-audit F03): the share rule still passes (the bounded floor draw carries < 1e-3), but a floor draw is
    # never certified and 4 draws cannot meet the ESS criterion, so the result is a diagnostic, not an acceptance
    # (v0.3 asserted ok["accepted"] here).
    with pytest.raises(EvidenceGuardError, match="certification"):
        guarded_log_evidence(ll, np.array(["valid", "valid", "valid", "floor"]),
                             log_l_upper=np.array([-1.0, -1.2, -0.9, -10.0]))
    ok = guarded_log_evidence(ll, np.array(["valid", "valid", "valid", "floor"]),
                              log_l_upper=np.array([-1.0, -1.2, -0.9, -10.0]), allow_bounded=True)
    assert np.isfinite(ok["log_z"]) and not ok["accepted"] and ok["floor_share"] < 1e-3
    assert not any("floor draws could carry" in r for r in ok["reasons"])
    with pytest.raises(EvidenceGuardError, match="floor"):  # a model whose draws are ALL at the floor
        guarded_log_evidence(np.full(4, -696.0), np.array(["floor"] * 4))
    with pytest.raises(EvidenceGuardError, match="tail"):
        guarded_log_evidence(np.array([-5.0, -0.5]), np.array(["valid", "tail"]), log_l_upper=np.array([-5.0, 0.0]))


def test_guarded_evidence_matches_exact_mean_and_has_error():
    rng = np.random.default_rng(0)
    x = rng.normal(size=20000)
    ll = -0.5 * x**2
    # v0.4: an exact likelihood must be declared as such (default certification 'unspecified' is never accepted)
    # v0.5 (Codex PR #80): acceptance also needs an independent outer-integration reference (here the closed form)
    ref = nsinfer.IntegrationReference(float(np.log(1 / np.sqrt(2))), 0.0, "analytic", "E[exp(-x^2/2)], x ~ N(0,1)")
    r = guarded_log_evidence(ll, np.array(["valid"] * len(x)), certifications="exact", integration_reference=ref)
    assert r["accepted"]
    assert r["log_z"] == pytest.approx(np.log(1 / np.sqrt(2)), abs=3 * r["stat_err"] + 1e-3)
    assert 0 < r["stat_err"] < 0.01


def test_budget_keeps_sources_apart():
    b = EvidenceBudget(1.2, 0.05, {"P0": 1.2, "P1": 0.4}, {"PP": 1.2, "CSS": 2.0}, {"bw0.5": 1.25, "bw2": 1.1})
    s = b.summary()
    assert s["prior_spread"] == pytest.approx(0.8) and s["model_family_spread"] == pytest.approx(0.8)
    assert s["observational_spread"] == pytest.approx(0.15) and s["numerical"] == 0.05


def test_validated_emulator_holdout_and_ood_rejection():
    rng = np.random.default_rng(1)
    f = lambda x: np.sin(3 * x[:, 0]) + 0.5 * x[:, 1] ** 2
    xt, xh = rng.uniform(-1, 1, (120, 2)), rng.uniform(-0.9, 0.9, (60, 2))
    em = ValidatedEmulator(xt, f(xt), xh, f(xh), max_holdout_abs=0.05, min_cover_2sigma=0.8)
    assert em.validation["max_abs"] < 0.05 and em.validation["cover_2sigma"] > 0.8
    em.predict(np.array([[0.2, -0.3]]))
    with pytest.raises(OutOfDistributionError):
        em.predict(np.array([[3.0, 0.0]]))


def test_sbc_harness_calibrated_and_detects_miscalibration():
    prior = lambda rng: rng.normal()
    sim = lambda th, rng: th + rng.normal(size=10)
    good = lambda d, n, rng: rng.normal(d.sum() / (len(d) + 1), 1 / np.sqrt(len(d) + 1), n)
    bad = lambda d, n, rng: rng.normal(d.sum() / (len(d) + 1), 0.3 / np.sqrt(len(d) + 1), n)   # overconfident
    assert run_sbc(prior, sim, good, n_sims=400)["p_uniform"] > 0.01
    assert run_sbc(prior, sim, bad, n_sims=400)["p_uniform"] < 1e-4
