"""Inference utilities: importance-sampling diagnostics, nested sampling, sensitivity analysis, calibration checks,
a Gaussian-process emulator and neutron-star mass populations.

* kish_ess / pareto_khat: effective sample size and the generalized-Pareto tail shape of importance weights
  (Vehtari, Gelman & Gabry 2015/2024: khat > 0.7 means the importance-sampling estimate is unreliable).
* nested_evidence: thin wrapper over dynesty (ln Z with its outer sampling error; v0.4 carries inner state).
* IntegrationReference (v0.5): independent outer-integration reference required before any evidence is accepted.
* sobol_indices: first-order and total Sobol indices (Saltelli 2010 / Jansen estimators).
* sbc_uniformity: rank histogram chi-square for simulation-based calibration (Talts et al. 2018).
* GPEmulator: RBF-ARD Gaussian process with type-II maximum likelihood (no external dependency).
* Populations: flat and two-Gaussian mass functions truncated at M_max(EOS), with explicit normalization.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2 as chi2_dist, genpareto, norm


def kish_ess(weights: np.ndarray) -> float:
    """Kish effective sample size (sum w)^2 / sum w^2 of non-negative weights (not log weights)."""
    w = np.asarray(weights, float)
    if w.size == 0 or not np.isfinite(w).all() or np.any(w < 0) or not np.any(w > 0):
        raise ValueError("weights must be non-empty, finite and non-negative, with at least one positive")
    w = w / w.max()
    return float(w.sum() ** 2 / np.sum(w * w))


def pareto_khat(log_weights: np.ndarray) -> float:
    """Generalized-Pareto shape fitted to the largest M = min(n/5, 3 sqrt(n)) weights (PSIS diagnostic)."""
    lw = np.sort(np.asarray(log_weights, float))
    n = len(lw)
    m = int(min(n / 5, 3 * np.sqrt(n)))
    tail = np.exp(lw[-m:] - lw[-1])
    u = np.exp(lw[-m - 1] - lw[-1])
    exc = tail - u
    # v0.3 (post-audit F14): a degenerate tail (all excesses ~0, e.g. equal weights) has no defined Pareto shape; v0.2
    # returned the optimizer's arbitrary 1.5. Report NaN (undefined, diagnostically benign) instead.
    if m < 5 or np.ptp(exc) <= 1e-12 * max(1.0, float(np.max(np.abs(exc)))) or np.max(exc) <= 1e-12:
        return float("nan")
    k, _, _ = genpareto.fit(exc, floc=0)
    return float(k)


# Certification vocabulary shared with nslike.guard (kept as a copy so nsinfer does not import nslike; equality is
# tested in test_final_audit_corrections.py). Ordered strongest -> weakest.
CERTIFICATIONS = ("exact", "assumption-conditional", "uncertified")


def _worst_certification(certs) -> str:
    cs = [str(c) for c in certs]
    if "unspecified" in cs:
        return "unspecified"
    bad = sorted(set(cs) - set(CERTIFICATIONS))
    if bad:
        raise EvidenceInputError(f"unknown certification value(s) {bad}; allowed {CERTIFICATIONS}")
    return max(cs, key=CERTIFICATIONS.index) if cs else "unspecified"


NESTED_ERROR_SCOPE = "outer dynesty sampling error only; excludes any inner-likelihood (KDE, quadrature) error"


# ---------------------------------------------------------------------------------------------------------------------
# v0.5 (2026-11-02, final re-verification F03, Codex PR #80). Codex integrated an honestly exact two-level likelihood
# (L = 1e8 on [0, 1e-6), 1 elsewhere, Uniform[0, 1] prior) with 2,000 IID draws, none of which hit the narrow region
# (probability 0.998). v0.4 accepted ln Z = 0 with bootstrap error 0 and ESS 2000; the true ln Z is 4.6151 nat.
# Exact pointwise values, bootstrap spread, ESS, PSIS khat and dynesty's logz_err all describe the draws that were made;
# none of them can show that the draws cover the prior. Acceptance therefore now also requires an outer-integration
# reference obtained independently of those draws, and every result carries an explicit outer error budget.
# ---------------------------------------------------------------------------------------------------------------------

# Methods that can establish outer-integration accuracy independently of the sample being checked. Sample-derived
# diagnostics (bootstrap, ESS, khat, dynesty logz_err, a rerun of the same estimator) are deliberately not methods.
INTEGRATION_METHODS = ("analytic", "independent-quadrature")


@dataclass(frozen=True)
class IntegrationReference:
    """An outer-integration reference for ln Z, obtained independently of the draws/sampler being validated.

    ``log_z``: the reference ln Z (nats; -inf allowed for a demonstrated zero evidence).
    ``abs_err``: the declared bound on |reference - true ln Z| in nats (0 for a closed form evaluated in float64 is
                 acceptable; a quadrature must state its verified error, e.g. from a refinement study).
    ``method``: one of INTEGRATION_METHODS.
    ``provenance``: how the reference and its error were obtained (formula / source, or quadrature rule, grid and
                    refinement result). Required, non-empty.

    The guard cannot verify a caller's reference, just as it cannot verify a declared 'exact' certification: supplying
    one asserts that it was computed for the same integrand and prior by a method that does not reuse the draws.
    """
    log_z: float
    abs_err: float
    method: str
    provenance: str

    def __post_init__(self) -> None:
        if self.method not in INTEGRATION_METHODS:
            raise EvidenceInputError(f"integration reference method {self.method!r} not in {INTEGRATION_METHODS}; "
                                     "sample diagnostics (bootstrap, ESS, khat, sampler error) are not validations")
        lz = self.log_z
        if isinstance(lz, (bool, np.bool_)) or not isinstance(lz, (int, float, np.floating, np.integer)) \
                or np.isnan(lz) or np.isposinf(lz):
            raise EvidenceInputError(f"integration reference log_z must be a finite number or -inf, got {lz!r}")
        e = self.abs_err
        if isinstance(e, (bool, np.bool_)) or not isinstance(e, (int, float, np.floating, np.integer)) \
                or not np.isfinite(e) or e < 0:
            raise EvidenceInputError(f"integration reference abs_err must be a finite number >= 0, got {e!r}")
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise EvidenceInputError("integration reference provenance must be a non-empty description")


def _integration_check(log_z: float, reference, max_integration_err: float) -> tuple[dict, list[str]]:
    """Outer-integration part of the error budget and the acceptance reasons it raises."""
    if reference is None:
        return (dict(integration_validated=False, integration_method=None, reference_log_z=float("nan"),
                     reference_abs_err=float("nan"), discrepancy=float("nan"), integration_error=float("inf")),
                ["no independent outer-integration validation (integration_reference): exact pointwise values, "
                 "bootstrap error, ESS/khat and sampler error describe the draws, not coverage of the prior"])
    if not isinstance(reference, IntegrationReference):
        raise EvidenceInputError("integration_reference must be an nsinfer.IntegrationReference")
    ref = float(reference.log_z)
    if np.isneginf(ref) and np.isneginf(log_z):
        disc = 0.0
    elif np.isfinite(ref) and np.isfinite(log_z):
        disc = abs(float(log_z) - ref)
    else:
        disc = float("inf")
    err = disc + float(reference.abs_err)
    reasons = []
    if not (err <= max_integration_err):
        reasons.append(f"outer integration error {err:.3g} nat (|ln Z - reference| {disc:.3g} + reference error "
                       f"{float(reference.abs_err):.3g}; {reference.method}) > {max_integration_err}")
    return (dict(integration_validated=not reasons, integration_method=reference.method, reference_log_z=ref,
                 reference_abs_err=float(reference.abs_err), discrepancy=disc, integration_error=err), reasons)


def nested_evidence(loglike, prior_transform, ndim: int, nlive: int = 400, seed: int = 0, dlogz: float = 0.1,
                    inner_certification: str | None = None, max_stat_err: float = 0.1,
                    integration_reference: IntegrationReference | None = None, max_integration_err: float = 0.1,
                    max_halfwidth: float = 0.1) -> dict:
    """dynesty ln Z with its error (numerical utility).

    v0.4 (2026-11-01, final-audit F03, Codex PR #78): ``logz_err`` is dynesty's *outer* sampling error only
    (``logz_err_scope``); it never includes the error of the likelihood being integrated. Codex integrated a KDE
    likelihood ratio that is biased by 34.09 nats and dynesty reported a small error. Inner state is now carried:

    * if ``loglike`` returns an object with ``log_l`` and ``certification`` (an ``nslike`` ``LikelihoodEval``), the
      wrapper records the weakest certification, the largest half-width and the number of non-valid statuses seen at
      the evaluated points (a sampled record, not a bound over the whole prior), and integrates ``log_l``;
    * if it returns a float, the inner certification is ``inner_certification`` as declared by the caller
      (default: unspecified).

    v0.5 (2026-11-02, F03, Codex PR #80): ``accepted`` is True only if ALL of
      - every inner evaluation is certified ``exact`` (declared or recorded) and none has a non-valid status;
      - the largest inner half-width seen is <= ``max_halfwidth`` (an 'exact' object carrying a wide interval is not
        treated as exact on the enum alone);
      - ``logz_err <= max_stat_err`` (a sampler diagnostic, never an accuracy certificate on its own);
      - ``integration_reference`` (an ``IntegrationReference`` computed independently of this run) agrees with
        ``logz``: |logz - reference| + reference abs_err <= ``max_integration_err``.
    Otherwise the result is a diagnostic (``accepted=False`` with ``reasons``). ``error_budget`` lists the components
    separately.
    """
    import dynesty
    if inner_certification is not None and inner_certification not in CERTIFICATIONS:
        raise EvidenceInputError(f"inner_certification must be one of {CERTIFICATIONS}")
    for k, v in (("max_stat_err", max_stat_err), ("max_integration_err", max_integration_err),
                 ("max_halfwidth", max_halfwidth)):
        if isinstance(v, (bool, np.bool_)) or not (np.isfinite(v) and v >= 0):
            raise EvidenceInputError(f"{k} must be a finite non-negative number")
    if integration_reference is not None and not isinstance(integration_reference, IntegrationReference):
        raise EvidenceInputError("integration_reference must be an nsinfer.IntegrationReference")
    seen = dict(certs=set(), max_half_width=0.0, n_nonvalid=0, n_objects=0, n_floats=0)

    def wrapped(x):
        v = loglike(x)
        if hasattr(v, "log_l") and hasattr(v, "certification"):
            seen["n_objects"] += 1
            seen["certs"].add(v.certification)
            hw = float(getattr(v, "half_width", np.nan))
            if np.isfinite(hw):
                seen["max_half_width"] = max(seen["max_half_width"], hw)
            elif not np.isneginf(v.log_l):
                seen["max_half_width"] = np.inf
            if getattr(v, "status", "valid") != "valid":
                seen["n_nonvalid"] += 1
            return float(v.log_l)
        seen["n_floats"] += 1
        return float(v)

    rng = np.random.default_rng(seed)
    s = dynesty.NestedSampler(wrapped, prior_transform, ndim, nlive=nlive, rstate=rng)
    s.run_nested(dlogz=dlogz, print_progress=False)
    r = s.results
    certs = set(seen["certs"])
    if seen["n_floats"]:
        certs.add(inner_certification if inner_certification is not None else "unspecified")
    inner = _worst_certification(certs)
    logz_err = float(r.logzerr[-1])
    reasons = []
    if inner != "exact":
        reasons.append(f"inner likelihood certification {inner!r}: dynesty's error does not cover it")
    if seen["n_nonvalid"]:
        reasons.append(f"{seen['n_nonvalid']} inner evaluation(s) with a non-valid status")
    inner_hw = float(seen["max_half_width"]) if seen["n_objects"] else float("nan")
    if seen["n_objects"] and not (inner_hw <= max_halfwidth):
        reasons.append(f"inner half-width {inner_hw:.3g} nat seen at sampled points > {max_halfwidth}")
    if not (np.isfinite(logz_err) and logz_err <= max_stat_err):
        reasons.append(f"outer sampling error {logz_err:.3g} > {max_stat_err}")
    logz = float(r.logz[-1])
    integ, integ_reasons = _integration_check(logz, integration_reference, max_integration_err)
    reasons.extend(integ_reasons)
    budget = dict(inner_half_width_sampled=inner_hw, outer_sampler_err=logz_err, **integ,
                  sampler_err_role="diagnostic: dynesty's estimate from this run, not an accuracy certificate",
                  total_outer_bound=(integ["integration_error"] + (inner_hw if np.isfinite(inner_hw) else 0.0)))
    return dict(logz=logz, logz_err=logz_err, n_calls=int(np.sum(r.ncall)),
                logz_err_scope=NESTED_ERROR_SCOPE, inner_certification=inner,
                inner_max_half_width_sampled=inner_hw,
                inner_n_nonvalid=int(seen["n_nonvalid"]), accepted=not reasons, reasons=reasons,
                error_budget=budget,
                criteria=dict(max_stat_err=max_stat_err, max_integration_err=max_integration_err,
                              max_halfwidth=max_halfwidth))


def sobol_indices(f, bounds: np.ndarray, n: int = 20000, seed: int = 0) -> dict[str, np.ndarray]:
    """f maps (N, d) -> (N,). Uniform inputs on bounds (d, 2). Returns first-order S1 and total ST."""
    rng = np.random.default_rng(seed)
    b = np.asarray(bounds, float)
    d = len(b)
    a_m = b[:, 0] + (b[:, 1] - b[:, 0]) * rng.random((n, d))
    b_m = b[:, 0] + (b[:, 1] - b[:, 0]) * rng.random((n, d))
    fa, fb = f(a_m), f(b_m)
    var = np.var(np.concatenate([fa, fb]))
    s1, st = np.empty(d), np.empty(d)
    for i in range(d):
        abi = a_m.copy()
        abi[:, i] = b_m[:, i]
        fabi = f(abi)
        s1[i] = np.mean(fb * (fabi - fa)) / var          # Saltelli 2010
        st[i] = 0.5 * np.mean((fa - fabi) ** 2) / var     # Jansen 1999
    return dict(S1=s1, ST=st)


def sbc_uniformity(ranks: np.ndarray, n_post: int, n_bins: int = 20) -> float:
    """p-value of a chi-square test that SBC ranks (0..n_post) are uniform."""
    ranks = np.asarray(ranks)
    if ranks.size == 0 or not np.all((ranks >= 0) & (ranks <= n_post)):
        raise ValueError(f"ranks must be non-empty and lie in 0..{n_post}")
    counts, _ = np.histogram(ranks, bins=n_bins, range=(-0.5, n_post + 0.5))
    expected = len(ranks) / n_bins
    stat = float(np.sum((counts - expected) ** 2 / expected))
    return float(chi2_dist.sf(stat, n_bins - 1))


@dataclass
class GPEmulator:
    x: np.ndarray
    y: np.ndarray
    noise: float = 1e-6
    params: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.x = np.atleast_2d(np.asarray(self.x, float))
        self.y = np.asarray(self.y, float)
        self._mu, self._sd = self.x.mean(0), self.x.std(0) + 1e-12
        self._ym, self._ys = self.y.mean(), self.y.std() + 1e-12
        xs, ys = (self.x - self._mu) / self._sd, (self.y - self._ym) / self._ys
        d = xs.shape[1]

        def nll(p):
            ls, amp, nz = np.exp(p[:d]), np.exp(p[d]), np.exp(p[d + 1])
            k = self._kernel(xs, xs, ls, amp) + (nz + 1e-10) * np.eye(len(xs))
            try:
                c = np.linalg.cholesky(k)
            except np.linalg.LinAlgError:
                return 1e25
            a = np.linalg.solve(c.T, np.linalg.solve(c, ys))
            return float(0.5 * ys @ a + np.sum(np.log(np.diag(c))))
        p0 = np.r_[np.zeros(d), 0.0, np.log(max(self.noise, 1e-8))]
        bounds = [(-6.0, 6.0)] * d + [(-8.0, 8.0), (-25.0, 2.0)]
        self.params = minimize(nll, p0, method="L-BFGS-B", bounds=bounds).x
        ls, amp, nz = np.exp(self.params[:d]), np.exp(self.params[d]), np.exp(self.params[d + 1])
        k = self._kernel(xs, xs, ls, amp) + (nz + 1e-10) * np.eye(len(xs))
        self._chol = np.linalg.cholesky(k)
        self._alpha = np.linalg.solve(self._chol.T, np.linalg.solve(self._chol, ys))
        self._xs, self._ls, self._amp = xs, ls, amp

    @staticmethod
    def _kernel(a: np.ndarray, b: np.ndarray, ls: np.ndarray, amp: float) -> np.ndarray:
        d2 = (((a[:, None, :] - b[None, :, :]) / ls) ** 2).sum(-1)
        return amp * np.exp(-0.5 * d2)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xs = (np.atleast_2d(np.asarray(x, float)) - self._mu) / self._sd
        ks = self._kernel(xs, self._xs, self._ls, self._amp)
        mean = ks @ self._alpha
        v = np.linalg.solve(self._chol, ks.T)
        var = np.maximum(self._amp - np.sum(v * v, axis=0), 1e-14)
        return mean * self._ys + self._ym, np.sqrt(var) * self._ys


@dataclass(frozen=True)
class FlatMassPopulation:
    m_lo: float = 1.0

    def logpdf(self, m: np.ndarray, m_max: float) -> np.ndarray:
        m = np.asarray(m, float)
        if not m_max > self.m_lo:          # empty support: no mass is allowed
            return np.full(m.shape, -np.inf)
        return np.where((m >= self.m_lo) & (m <= m_max), -np.log(m_max - self.m_lo), -np.inf)


@dataclass(frozen=True)
class TwoGaussianMassPopulation:
    """Mixture w N(mu1, s1) + (1 - w) N(mu2, s2) truncated to [m_lo, M_max(EOS)] and renormalized.
    Parameters must be supplied from a cited population analysis (none shipped)."""
    w: float
    mu1: float
    s1: float
    mu2: float
    s2: float
    m_lo: float = 1.0

    def logpdf(self, m: np.ndarray, m_max: float) -> np.ndarray:
        m = np.asarray(m, float)
        pdf = self.w * norm.pdf(m, self.mu1, self.s1) + (1 - self.w) * norm.pdf(m, self.mu2, self.s2)
        cdf = lambda x: self.w * norm.cdf(x, self.mu1, self.s1) + (1 - self.w) * norm.cdf(x, self.mu2, self.s2)
        z = cdf(m_max) - cdf(self.m_lo)
        if not (m_max > self.m_lo and z > 0):          # empty support: no mass is allowed
            return np.full(m.shape, -np.inf)
        with np.errstate(divide="ignore"):
            return np.where((m >= self.m_lo) & (m <= m_max), np.log(pdf / z), -np.inf)


# ---------------------------------------------------------------------------------------------------------------------
# v0.2 (2026-10-31): guarded evidence, separated error budget, validated emulator with OOD rejection, SBC harness.
# ---------------------------------------------------------------------------------------------------------------------

class EvidenceGuardError(RuntimeError):
    """The evidence would be carried by likelihood values the likelihood itself flags as unreliable."""


class EvidenceInputError(ValueError):
    """Malformed evidence inputs (shape, NaN, +inf, unknown status, inconsistent bounds). Never silently repaired."""


EVIDENCE_STATUSES = ("valid", "tail", "floor")


# v0.4 (final-audit F03) acceptance criteria. Defaults are the program's declared quantitative-evidence tolerance:
# 0.1 nat, the tolerance of the original validated likelihood scope (nslike.guard ``valid_halfwidth``), applied to the
# systematic half-width and to the Monte Carlo error separately; ESS >= 100 and PSIS khat <= 0.7 (Vehtari et al.
# 2024, JMLR 25, 72: above 0.7 the importance-sampling error estimate is unreliable); >= 20 bootstrap replicates
# (relative error of a bootstrap standard deviation ~ 1/sqrt(2 n_boot) ~ 16%). Callers may tighten or loosen them,
# and must then justify their values; the criteria used are returned with every result.
# v0.5 (F03, Codex PR #80): max_integration_err, the same 0.1-nat tolerance, bounds the outer-integration error
# measured against an independent IntegrationReference. It is the only criterion that speaks to integration accuracy;
# the others are screening diagnostics of the draws.
DEFAULT_CRITERIA = dict(max_halfwidth=0.1, max_stat_err=0.1, min_ess=100.0, max_khat=0.7, min_boot=20,
                        max_integration_err=0.1)


def _validate_evidence_inputs(log_l, statuses, log_w, log_l_upper, log_l_lower, certifications=None):
    ll = np.asarray(log_l, dtype=float)
    st = np.asarray(statuses)
    if ll.ndim != 1 or ll.size == 0:
        raise EvidenceInputError(f"log_l must be a non-empty 1-D array, got shape {ll.shape}")
    if st.shape != ll.shape:
        raise EvidenceInputError(f"statuses shape {st.shape} != log_l shape {ll.shape}")
    unknown = sorted({str(x) for x in st.tolist()} - set(EVIDENCE_STATUSES))
    if unknown:
        raise EvidenceInputError(f"unknown status value(s) {unknown}; allowed {EVIDENCE_STATUSES}")
    st = np.array([str(x) for x in st.tolist()], dtype=object)
    if np.isnan(ll).any():
        raise EvidenceInputError(f"{int(np.isnan(ll).sum())} NaN log-likelihood value(s)")
    if np.isposinf(ll).any():
        raise EvidenceInputError("+inf log-likelihood: an unbounded likelihood is not a supported input")
    lw = np.zeros_like(ll) if log_w is None else np.asarray(log_w, dtype=float)
    if lw.shape != ll.shape:
        raise EvidenceInputError(f"log_w shape {lw.shape} != log_l shape {ll.shape}")
    if np.isnan(lw).any() or np.isposinf(lw).any():
        raise EvidenceInputError("log_w must not contain NaN or +inf")
    if not np.isfinite(lw).any():
        raise EvidenceInputError("all prior weights are zero")
    up = lo = None
    if log_l_upper is not None:
        up = np.asarray(log_l_upper, dtype=float)
        if up.shape != ll.shape:
            raise EvidenceInputError(f"log_l_upper shape {up.shape} != log_l shape {ll.shape}")
        if np.isnan(up).any():
            raise EvidenceInputError(f"{int(np.isnan(up).sum())} NaN upper bound(s)")
        if np.any(up < ll - 1e-9 * np.maximum(1.0, np.abs(np.where(np.isfinite(ll), ll, 0.0)))):
            raise EvidenceInputError("an upper bound lies below its estimate")
    if log_l_lower is not None:
        lo = np.asarray(log_l_lower, dtype=float)
        if lo.shape != ll.shape:
            raise EvidenceInputError(f"log_l_lower shape {lo.shape} != log_l shape {ll.shape}")
        if np.isnan(lo).any() or np.isposinf(lo).any():
            raise EvidenceInputError("lower bounds must not be NaN or +inf")
        if np.any(lo > ll + 1e-9 * np.maximum(1.0, np.abs(np.where(np.isfinite(ll), ll, 0.0)))):
            raise EvidenceInputError("a lower bound lies above its estimate")
    if certifications is None:
        cert = np.full(ll.shape, "unspecified", dtype=object)
    else:
        cert = np.asarray(certifications, dtype=object)
        if cert.ndim == 0:
            cert = np.full(ll.shape, str(cert.item()), dtype=object)
        if cert.shape != ll.shape:
            raise EvidenceInputError(f"certifications shape {cert.shape} != log_l shape {ll.shape}")
        cert = np.array([str(x) for x in cert.tolist()], dtype=object)
        bad = sorted(set(cert.tolist()) - set(CERTIFICATIONS))
        if bad:
            raise EvidenceInputError(f"unknown certification value(s) {bad}; allowed {CERTIFICATIONS}")
        if np.any((cert == "exact") & (st != "valid")):
            raise EvidenceInputError("a draw is certified 'exact' but its status is not 'valid'")
    return ll, st, lw, up, lo, cert


def evidence_inputs(draws) -> dict:
    """Combine per-draw factor evaluations (``nslike`` ``LikelihoodEval`` objects) into ``guarded_log_evidence``
    keyword arguments, carrying status AND certification (v0.4, F02/F03 propagation).

    ``draws``: sequence over prior draws; each item is one LikelihoodEval or a sequence of them (independent factors
    whose log-likelihoods add). The product's estimate / bounds are sums; its status is the worst factor status and
    its certification the weakest factor certification. Returns dict(log_l, statuses, log_l_lower, log_l_upper,
    certifications)."""
    order = {"valid": 0, "tail": 1, "floor": 2}
    ll, lo, up, st, ce = [], [], [], [], []
    for d in draws:
        fs = [d] if hasattr(d, "log_l") else list(d)
        if not fs:
            raise EvidenceInputError("a draw has no likelihood factors")
        for f in fs:
            if not (hasattr(f, "certification") and hasattr(f, "status")):
                raise EvidenceInputError("evidence_inputs needs LikelihoodEval-like factors with status and "
                                         "certification; a plain float carries no certification")
        ll.append(float(sum(f.log_l for f in fs)))
        lo.append(float(sum(f.log_l_lower for f in fs)))
        up.append(float(sum(f.log_l_upper for f in fs)))
        st.append(max((str(f.status) for f in fs), key=order.__getitem__))
        ce.append(_worst_certification(f.certification for f in fs))
    return dict(log_l=np.array(ll), statuses=np.array(st, dtype=object), log_l_lower=np.array(lo),
                log_l_upper=np.array(up), certifications=np.array(ce, dtype=object))


def guarded_log_evidence(log_l: np.ndarray, statuses: np.ndarray, log_w: np.ndarray | None = None,
                         max_tail_share: float = 0.01, n_boot: int = 400, seed: int = 0,
                         log_l_upper: np.ndarray | None = None, log_l_lower: np.ndarray | None = None,
                         allow_bounded: bool = False, certifications=None, max_halfwidth: float | None = None,
                         max_stat_err: float | None = None, min_ess: float | None = None,
                         max_khat: float | None = None,
                         integration_reference: IntegrationReference | None = None,
                         max_integration_err: float | None = None) -> dict:
    """ln Z = ln mean_w L over prior draws (EOS samples), refusing to report a point estimate when unreliable draws
    could matter.

    v0.3 (2026-11-01, post-audit F03). Inputs are validated strictly (EvidenceInputError): 1-D equal shapes; statuses in
    {'valid', 'tail', 'floor'}; no NaN anywhere; no +inf log L; finite-or-(-inf) weights; upper bounds >= estimates and
    lower bounds <= estimates. log L = -inf is an intentional zero likelihood and is kept.

    Rules (thresholds unchanged from v0.2; the shares are now computed from *upper bounds*, so v0.3 is stricter):
    * every 'tail' or 'floor' draw with nonzero weight must carry a finite upper bound in ``log_l_upper``. v0.2 measured
      a tail draw's share from its own (possibly underestimated) value, so a known underestimate could be discarded
      (Codex counterexample 'tail_underestimate'); a missing or infinite bound is now a refusal;
    * the share of Z_upper (upper bounds for non-valid draws, estimates or upper bounds for valid ones) carried by
      'floor' draws and by 'tail' draws must each stay <= max_tail_share for the point estimate to be ``accepted``;
    * the returned interval [log_z_lower, log_z_upper] combines the supplied per-draw bounds (estimator/support
      systematics); ``stat_err`` is the bootstrap Monte Carlo error over draws, kept separate.

    v0.4 (2026-11-01, final-audit F03, Codex PR #78). v0.3 accepted a [-50, +50] nat interval, an ESS = 1 importance
    estimate with a 25.6-nat bootstrap error, and (through the composed likelihood) a 34-nat-biased evidence, because
    acceptance only meant "statuses valid and shares small". Three things are now kept apart in the result:

    * input validity (EvidenceInputError, as v0.3);
    * the support-share diagnostic (``tail_share`` / ``floor_share``, as v0.3);
    * ``accepted``: True only if ALL of
        - every live draw is certified ``exact`` (``certifications``; see ``nslike.guard``). Omitted certifications are
          'unspecified' and never accepted; ``assumption-conditional`` (A-CAL / A-ENV KDE bounds) is never accepted.
          Use ``evidence_inputs`` to carry the certification from LikelihoodEval objects. The guard cannot verify a
          caller's declaration: declaring 'exact' asserts the likelihood is exact (pointwise, with its quadrature
          error verified separately) and is the caller's documented responsibility;
        - the share rules pass;
        - systematic half-width (log_z_upper - log_z_lower) / 2 <= max_halfwidth;
        - bootstrap stat_err <= max_stat_err, measured with >= min_boot replicates;
        - Kish ESS of the evidence contributions >= min_ess, and PSIS khat <= max_khat where it is defined.
        - (v0.5) ``integration_reference``, an ``IntegrationReference`` obtained independently of these draws
          (closed form, or an independent quadrature with a verified error), agrees with the estimate:
          |log_z - reference| + reference abs_err <= max_integration_err.
      Defaults: ``DEFAULT_CRITERIA``; the criteria used are returned in ``criteria``.

    v0.5 (2026-11-02, final re-verification F03, Codex PR #80). Exact pointwise values, the bootstrap error, ESS and
    khat are diagnostics of the draws actually made; they cannot show the draws cover the prior (Codex: a 1e-6-wide
    region holding 99% of Z, missed by all 2,000 IID draws, was accepted at ln Z = 0 against a true 4.6151). Without an
    independent integration reference the result is never accepted. Every result carries ``error_budget``:
    pointwise systematic half-width, outer-integration error against the reference (inf when there is none), the
    bootstrap error (diagnostic only, not added: the reference discrepancy already measures this sample's realized
    error) and ``total_outer_bound`` = systematic half-width + integration error. No finite-sample accuracy guarantee
    is claimed beyond that comparison.

    A finite upper bound above its estimate is only a consistency check: the guard cannot prove a supplied bound is
    true. With ``allow_bounded=True`` a result with finite bounds that is not accepted is returned with
    ``accepted=False, status='bounded'`` (a diagnostic interval, never a certified evidence); otherwise
    EvidenceGuardError is raised.
    """
    from scipy.special import logsumexp
    crit = dict(DEFAULT_CRITERIA)
    for k, v in (("max_halfwidth", max_halfwidth), ("max_stat_err", max_stat_err), ("min_ess", min_ess),
                 ("max_khat", max_khat), ("max_integration_err", max_integration_err)):
        if v is not None:
            if not (np.isfinite(v) and v >= 0):
                raise EvidenceInputError(f"{k} must be a finite non-negative number")
            crit[k] = float(v)
    ll, st, lw, up, lo, cert = _validate_evidence_inputs(log_l, statuses, log_w, log_l_upper, log_l_lower,
                                                         certifications)
    live = np.isfinite(lw)
    nonvalid = (st != "valid") & live
    if nonvalid.any():
        if up is None:
            raise EvidenceGuardError(f"{int(nonvalid.sum())} tail/floor draw(s) without an upper bound; a share computed"
                                     " from the estimate itself is not a bound")
        if np.isposinf(up[nonvalid]).any():
            raise EvidenceGuardError("a tail/floor draw has an infinite upper bound: its contribution is unbounded")
    tot = ll + lw
    if not np.isfinite(tot).any() and (up is None or not np.isfinite((up + lw)[live]).any()):
        raise EvidenceGuardError("no finite likelihood values")
    lw_norm = logsumexp(lw[live])
    lz = float(logsumexp(tot[np.isfinite(tot)]) - lw_norm) if np.isfinite(tot).any() else -np.inf
    upper_ll = ll.copy() if up is None else np.where(st == "valid", np.maximum(ll, up), up)
    up_tot = upper_ll + lw
    fin_up = np.isfinite(up_tot)
    if np.isposinf(up_tot).any():
        lz_up = np.inf
        floor_share = tail_share = float("nan")
    else:
        lz_up = float(logsumexp(up_tot[fin_up]) - lw_norm) if fin_up.any() else -np.inf
        share = np.zeros_like(ll)
        if fin_up.any():
            share[fin_up] = np.exp(up_tot[fin_up] - logsumexp(up_tot[fin_up]))
        floor_share = float(share[st == "floor"].sum())
        tail_share = float(share[st == "tail"].sum())
    low_ll = np.where(st == "valid", ll if lo is None else lo, -np.inf if lo is None else lo)
    lo_tot = low_ll + lw
    lz_lo = float(logsumexp(lo_tot[np.isfinite(lo_tot)]) - lw_norm) if np.isfinite(lo_tot).any() else -np.inf
    # Monte Carlo error and weight diagnostics (computed before the decision; v0.3 computed them but ignored them)
    rng = np.random.default_rng(seed)
    n = len(ll)
    boots = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        t, wi = tot[i], lw[i]
        if np.isfinite(t).any() and np.isfinite(wi).any():
            boots.append(logsumexp(t[np.isfinite(t)]) - logsumexp(wi[np.isfinite(wi)]))
    ok = np.isfinite(tot)
    w = np.exp(tot[ok] - tot[ok].max()) if ok.any() else np.array([1.0])
    stat_err = float(np.std(boots)) if boots else float("nan")
    ess = kish_ess(w)
    khat = pareto_khat(tot[ok]) if ok.sum() >= 50 else float("nan")
    halfwidth = 0.5 * (lz_up - lz_lo) if np.isfinite(lz_up) and np.isfinite(lz_lo) else (
        0.0 if np.isneginf(lz_up) and np.isneginf(lz_lo) else np.inf)
    reasons = []
    if not np.isfinite(lz_up):
        reasons.append("unbounded upper evidence")
    if floor_share > max_tail_share:
        reasons.append(f"floor draws could carry {floor_share:.3f} of the evidence (limit {max_tail_share})")
    if tail_share > max_tail_share:
        reasons.append(f"tail draws could carry {tail_share:.3f} of the evidence (limit {max_tail_share})")
    uncert = sorted({str(c) for c in cert[live].tolist()} - {"exact"})
    if uncert:
        reasons.append(f"certification {uncert} for {int(((cert != 'exact') & live).sum())} live draw(s): only "
                       "'exact' likelihoods support an accepted evidence (A-CAL/A-ENV bounds are diagnostics)")
    if not (halfwidth <= crit["max_halfwidth"]):
        reasons.append(f"systematic half-width {halfwidth:.3g} nat > {crit['max_halfwidth']}")
    if len(boots) < crit["min_boot"]:
        reasons.append(f"Monte Carlo error measured with {len(boots)} bootstrap replicate(s) < {crit['min_boot']}")
    if not (np.isfinite(stat_err) and stat_err <= crit["max_stat_err"]):
        reasons.append(f"Monte Carlo error {stat_err:.3g} nat > {crit['max_stat_err']}")
    if not (ess >= crit["min_ess"]):
        reasons.append(f"effective sample size {ess:.3g} < {crit['min_ess']}")
    if np.isfinite(khat) and khat > crit["max_khat"]:
        reasons.append(f"Pareto khat {khat:.3g} > {crit['max_khat']}: importance weights too heavy-tailed")
    integ, integ_reasons = _integration_check(lz, integration_reference, crit["max_integration_err"])
    reasons.extend(integ_reasons)
    budget = dict(systematic_halfwidth=halfwidth, monte_carlo_stat_err=stat_err, **integ,
                  stat_err_role="diagnostic: bootstrap spread of these draws, not a coverage or accuracy certificate",
                  total_outer_bound=halfwidth + integ["integration_error"])
    accepted = not reasons
    if not accepted and not (allow_bounded and np.isfinite(lz_up)):
        raise EvidenceGuardError("; ".join(reasons))
    certification = _worst_certification(cert[live].tolist())
    return dict(log_z=lz, log_z_lower=lz_lo, log_z_upper=lz_up, stat_err=stat_err, ess=ess, khat=khat,
                tail_share=tail_share, floor_share=floor_share, floor_bound_share=floor_share,
                accepted=accepted, status="accepted" if accepted else "bounded", reasons=reasons,
                n_draws=int(n), n_finite=int(ok.sum()), n_boot=len(boots), systematic_halfwidth=halfwidth,
                certification=certification, error_budget=budget, criteria=crit)


@dataclass
class EvidenceBudget:
    """A log Bayes factor with its error sources kept apart (never summed into one number by this class)."""
    ln_b: float
    numerical: float            # outer error; v0.5: use error_budget['total_outer_bound'] of an ACCEPTED evidence
    prior_sensitivity: dict     # variant name -> ln B
    model_family_sensitivity: dict
    observational_systematics: dict   # e.g. KDE bandwidth x0.5 / x2, alternative analyses of the same data

    def spread(self, which: str) -> float:
        vals = list(getattr(self, which).values())
        return float(max(vals) - min(vals)) if vals else 0.0

    def summary(self) -> dict:
        return dict(ln_b=self.ln_b, numerical=self.numerical, prior_spread=self.spread("prior_sensitivity"),
                    model_family_spread=self.spread("model_family_sensitivity"),
                    observational_spread=self.spread("observational_systematics"))


class OutOfDistributionError(ValueError):
    pass


class EmulatorNotCertifiedError(RuntimeError):
    """Held-out validation did not meet caller-declared limits (or none were declared)."""


@dataclass
class ValidatedEmulator:
    """GP emulator with a held-out validation set and an explicit out-of-distribution guard.

    * fit on (x_train, y_train), validate on (x_hold, y_hold): RMSE, max error, and coverage of the predictive
      1- and 2-sigma intervals are stored in ``validation``;
    * ``predict`` raises OutOfDistributionError when a point lies outside the training hull in the sense of either
      (a) a standardized Mahalanobis distance above the largest training distance times ``ood_margin`` or
      (b) any coordinate outside the training range by more than ``range_margin`` of that range, or
      (c) a predictive sd above ``max_sd`` (if set). OOD points are never silently extrapolated.
    * v0.3 (post-audit F14): the validation record is a *certification gate*, not only a diagnostic. ``predict``
      raises EmulatorNotCertifiedError unless the caller declared acceptance limits (``max_holdout_rmse`` and/or
      ``max_holdout_abs``, plus ``min_cover_2sigma``) and the held-out set meets them, or ``diagnostic_only=True``
      was set explicitly (then results must not enter an inference). Range/ellipsoid checks do not detect holes in
      the training support: certification says nothing about regions without held-out points.
    """
    x_train: np.ndarray
    y_train: np.ndarray
    x_hold: np.ndarray
    y_hold: np.ndarray
    noise: float = 1e-6
    ood_margin: float = 1.05
    range_margin: float = 0.0
    max_sd: float | None = None
    max_holdout_rmse: float | None = None
    max_holdout_abs: float | None = None
    min_cover_2sigma: float | None = None
    diagnostic_only: bool = False

    def __post_init__(self) -> None:
        self.gp = GPEmulator(self.x_train, self.y_train, noise=self.noise)
        x = np.atleast_2d(self.x_train)
        self._mu, self._cov_inv = x.mean(0), np.linalg.pinv(np.cov(x.T).reshape(x.shape[1], x.shape[1]))
        self._lo, self._hi = x.min(0), x.max(0)
        self._dmax = float(np.max(self._maha(x)))
        m, s = self.gp.predict(self.x_hold)
        err = m - np.asarray(self.y_hold)
        z = np.abs(err) / s
        self.validation = dict(rmse=float(np.sqrt(np.mean(err**2))), max_abs=float(np.max(np.abs(err))),
                               cover_1sigma=float(np.mean(z < 1)), cover_2sigma=float(np.mean(z < 2)),
                               n_train=len(self.y_train), n_hold=len(self.y_hold))
        limits = dict(max_holdout_rmse=self.max_holdout_rmse, max_holdout_abs=self.max_holdout_abs,
                      min_cover_2sigma=self.min_cover_2sigma)
        fails = []
        if self.max_holdout_rmse is None and self.max_holdout_abs is None:
            fails.append("no held-out error limit declared")
        if self.min_cover_2sigma is None:
            fails.append("no coverage limit declared")
        if self.max_holdout_rmse is not None and self.validation["rmse"] > self.max_holdout_rmse:
            fails.append(f"holdout RMSE {self.validation['rmse']:.3g} > {self.max_holdout_rmse}")
        if self.max_holdout_abs is not None and self.validation["max_abs"] > self.max_holdout_abs:
            fails.append(f"holdout max error {self.validation['max_abs']:.3g} > {self.max_holdout_abs}")
        if self.min_cover_2sigma is not None and self.validation["cover_2sigma"] < self.min_cover_2sigma:
            fails.append(f"2-sigma coverage {self.validation['cover_2sigma']:.3f} < {self.min_cover_2sigma}")
        self.certification = dict(certified=not fails, failures=fails, limits=limits)

    def _maha(self, x: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(x) - self._mu
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self._cov_inv, d))

    def in_distribution(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, float))
        span = self._hi - self._lo
        inside = np.all((x >= self._lo - self.range_margin * span) & (x <= self._hi + self.range_margin * span), axis=1)
        return inside & (self._maha(x) <= self.ood_margin * self._dmax)

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self.certification["certified"] and not self.diagnostic_only:
            raise EmulatorNotCertifiedError("emulator not certified for inference: "
                                            + "; ".join(self.certification["failures"]))
        ok = self.in_distribution(x)
        if not ok.all():
            raise OutOfDistributionError(f"{int((~ok).sum())} point(s) outside the training distribution")
        m, s = self.gp.predict(x)
        if self.max_sd is not None and np.any(s > self.max_sd):
            raise OutOfDistributionError("predictive sd above max_sd")
        return m, s


def run_sbc(prior_sample, simulate, posterior_sample, n_sims: int = 200, n_post: int = 99, seed: int = 0) -> dict:
    """Simulation-based calibration (Talts et al. 2018) for a scalar parameter.
    prior_sample(rng) -> theta; simulate(theta, rng) -> data; posterior_sample(data, n, rng) -> array of n draws.
    Returns ranks and the uniformity p-value (sbc_uniformity)."""
    rng = np.random.default_rng(seed)
    ranks = []
    for _ in range(n_sims):
        th = prior_sample(rng)
        d = simulate(th, rng)
        post = np.asarray(posterior_sample(d, n_post, rng))
        ranks.append(int(np.sum(post < th)))
    ranks = np.array(ranks)
    return dict(ranks=ranks, p_uniform=sbc_uniformity(ranks, n_post), n_sims=n_sims, n_post=n_post)

# Curated distribution API; generated without modifying kernels.
__all__ = ['kish_ess', 'pareto_khat', 'IntegrationReference', 'nested_evidence', 'sobol_indices', 'sbc_uniformity', 'GPEmulator', 'FlatMassPopulation', 'TwoGaussianMassPopulation', 'EvidenceGuardError', 'EvidenceInputError', 'evidence_inputs', 'guarded_log_evidence', 'EvidenceBudget', 'OutOfDistributionError', 'EmulatorNotCertifiedError', 'ValidatedEmulator', 'run_sbc']
__api_stability__ = {'kish_ess': 'experimental', 'pareto_khat': 'experimental', 'IntegrationReference': 'experimental', 'nested_evidence': 'experimental', 'sobol_indices': 'experimental', 'sbc_uniformity': 'experimental', 'GPEmulator': 'experimental', 'FlatMassPopulation': 'experimental', 'TwoGaussianMassPopulation': 'experimental', 'EvidenceGuardError': 'experimental', 'EvidenceInputError': 'experimental', 'evidence_inputs': 'experimental', 'guarded_log_evidence': 'experimental', 'EvidenceBudget': 'experimental', 'OutOfDistributionError': 'experimental', 'EmulatorNotCertifiedError': 'experimental', 'ValidatedEmulator': 'experimental', 'run_sbc': 'experimental'}
