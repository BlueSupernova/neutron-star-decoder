"""GW170817 tidal likelihood from the GWTC-1 posterior samples (DCC P1800370-v5, IMRPhenomPv2NRT).

At the measured chirp mass, the EOS marginal likelihood is (derivation in the toolkit contract C-GW):
    L(EOS) proportional to (M_max - m_lo)^-2  integral over allowed q of  p(q, Lt_EOS(q) | D) / pi(Lt | q)
* p(q, Lt | D): reflected 2D KDE of the posterior in (q, Lt) (reflections at q = 1 and Lt = 0).
* pi(Lt | q): exact. With Lambda_1, Lambda_2 ~ U[0, 5000], Lt = a(q) L1 + b(q) L2 is a sum of two uniforms
  (trapezoidal density). The component-mass Jacobian appears in both analysis and population priors and cancels.
* delta-Lambda-tilde is marginalized under the analysis prior (GW data barely constrain it): a declared approximation.
* Source-frame masses use z from the median luminosity distance (Hubble law, H0 = 67.9 km/s/Mpc).
Synthetic bulk checks are selected examples, not real-data accuracy guarantees.
The published interval discrepancy remains unresolved; KDE likelihoods are uncertified. `log_marginal(..., return_depth=True)` reports each curve's depth so tail curves are
flagged instead of silently returning a KDE floor.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .eos_marginal import Branch, BranchPrior, _trap_log_weights
from .guard import _SUP, _UNS, _ZERO, CERT_EXACT, DepthErrorModel, LikelihoodEval, apply_policy, integrate
from .kde import GridKDE2D

LAMBDA_MAX_PRIOR = 5000.0
# Depth calibration from the synthetic gate (contract C-GW): |error| <= 0.07 nats for depth >= -1.5; 0.2-0.4 nats
# (always optimistic) for depth in [-5.3, -2]; 1.8 nats at -6; at depth <= -10 the KDE has no resolved support.
DEPTH_VALID = -1.5
DEPTH_FLOOR = -10.0
C_KMS = 299792.458


def lambda_tilde_coeffs(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lt = a L1 + b L2 for m2 = q m1 (Flanagan & Hinderer 2008 / Favata 2014 definition)."""
    q = np.asarray(q, float)
    m1, m2 = 1.0 / (1 + q), q / (1 + q)
    a = 16 / 13 * (m1 + 12 * m2) * m1**4
    b = 16 / 13 * (m2 + 12 * m1) * m2**4
    return a, b


def lambda_tilde(q: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    a, b = lambda_tilde_coeffs(q)
    return a * l1 + b * l2


def prior_lt_given_q(lt: np.ndarray, q: np.ndarray, lmax: float = LAMBDA_MAX_PRIOR) -> np.ndarray:
    """Exact density of a U[0, A] + U[0, B] variable (A = a lmax, B = b lmax): a trapezoid."""
    a, b = lambda_tilde_coeffs(q)
    big, small = np.maximum(a, b) * lmax, np.minimum(a, b) * lmax
    lt = np.asarray(lt, float)
    out = np.where(lt < small, lt / (big * small), 1.0 / big)
    out = np.where(lt > big, (big + small - lt) / (big * small), out)
    return np.where((lt < 0) | (lt > big + small), 0.0, out)


def chirp_mass(m1: np.ndarray, m2: np.ndarray) -> np.ndarray:
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def masses(mc: float, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m1 = mc * (1 + q) ** 0.2 / q**0.6
    return m1, q * m1


@dataclass
class GWTidalLikelihood:
    q: np.ndarray
    lt: np.ndarray
    mc_source: float
    bw_scale: float = 1.0
    kde: GridKDE2D = field(init=False, repr=False)

    def __post_init__(self) -> None:
        q, lt = np.asarray(self.q, float), np.asarray(self.lt, float)
        xs = [np.c_[q, lt], np.c_[2 - q, lt], np.c_[q, -lt], np.c_[2 - q, -lt]]  # reflections at q=1, Lt=0
        # whitening and bandwidth from the original samples; reflections only fold boundary mass back
        self.kde = GridKDE2D(np.vstack(xs), bw_scale=self.bw_scale, reference=np.c_[q, lt])

    @property
    def log_peak(self) -> float:
        return self.kde.log_peak + np.log(4.0)

    def log_post(self, q: np.ndarray, lt: np.ndarray) -> np.ndarray:
        return self.kde.logpdf(np.c_[q, lt]) + np.log(4.0)

    depth_valid = DEPTH_VALID
    depth_floor = DEPTH_FLOOR

    @property
    def error_model(self) -> DepthErrorModel:
        return DepthErrorModel.for_estimator(self.kde.n_eff, self.bw_scale)

    def evaluate(self, branches: Sequence[Branch], lambda_of_branch: Sequence[np.ndarray], m_lo: float = 1.0,
                 n_q: int = 400, branch_prior: BranchPrior = BranchPrior(), max_unsupported_share: float = 0.01,
                 support_assumption: str = "envelope") -> LikelihoodEval:
        """Branch-pair marginal likelihood with integrated support bounds (v0.3, post-audit F01/F02).

            L(EOS) = (M_max - m_lo)^-2  int dq  sum_{b1, b2} w_b1(m1) w_b2(m2)  p(q, Lt_{b1 b2}(q) | D) / pi(Lt | q)

        with Lt_{b1 b2} = a(q) Lambda_b1(m1) + b(q) Lambda_b2(m2): each component star is a physical star on one
        allowed stable branch; w is the normalized branch-population prior (``BranchPrior``; default 'equal').
        History: v0.1-v0.2 averaged Lambda over the branches containing each mass *before* evaluating the
        nonlinear likelihood, i.e. evaluated a nonexistent mean star (Codex audit F01: +2.279 nats on an exact
        two-branch fixture). Nodes where Lt leaves the analysis prior support carry no information: unsupported,
        with an infinite upper bound (no envelope is defensible where pi(Lt | q) = 0).
        """
        if len(branches) != len(lambda_of_branch):
            raise ValueError("one Lambda array per branch")
        for b, lb in zip(branches, lambda_of_branch):
            lb = np.asarray(lb, float)
            if lb.shape != b.m.shape or not np.isfinite(lb).all() or (lb <= 0).any():
                raise ValueError("Lambda arrays must be finite, positive and aligned with each branch's masses")
        if not branches:
            return LikelihoodEval(-np.inf, -np.inf, "valid", -np.inf, -np.inf, 0.0, 0.0, ("exact zero",),
                                  certification=CERT_EXACT)
        m_max = max(float(b.m.max()) for b in branches)
        qs = np.linspace(0.4, 1.0, n_q)
        m1, m2 = masses(self.mc_source, qs)
        allowed = (m2 >= m_lo) & (m1 <= m_max)
        if not allowed.any() or m_max <= m_lo:
            return LikelihoodEval(-np.inf, -np.inf, "valid", -np.inf, -np.inf, 0.0, 0.0, ("exact zero",),
                                  certification=CERT_EXACT)
        nb = len(branches)
        cov1 = np.array([(m1 >= b.m.min()) & (m1 <= b.m.max()) for b in branches]) & allowed
        cov2 = np.array([(m2 >= b.m.min()) & (m2 <= b.m.max()) for b in branches]) & allowed
        w1, w2 = branch_prior.matrix(cov1), branch_prior.matrix(cov2)
        lam1 = np.array([np.exp(np.interp(m1, b.m, np.log(lb))) for b, lb in zip(branches, lambda_of_branch)])
        lam2 = np.array([np.exp(np.interp(m2, b.m, np.log(lb))) for b, lb in zip(branches, lambda_of_branch)])
        try:
            model = self.error_model
        except AttributeError:      # objects without a KDE (exact test posteriors) and no declared model
            model = DepthErrorModel.generic(DEPTH_VALID, DEPTH_FLOOR)
        lw_q = _trap_log_weights(qs) - 2 * np.log(m_max - m_lo)
        terms, depths, classes, envs = [], [], [], []
        for i in range(nb):
            for j in range(nb):
                use = (w1[i] > 0) & (w2[j] > 0)
                t = np.full(n_q, -np.inf)
                dd = np.full(n_q, np.nan)
                cc = np.full(n_q, _ZERO)
                ee = np.full(n_q, -np.inf)
                if use.any():
                    q_u = qs[use]
                    lt = lambda_tilde(q_u, lam1[i, use], lam2[j, use])
                    pri = prior_lt_given_q(lt, q_u)
                    base = np.log(w1[i, use]) + np.log(w2[j, use]) + lw_q[use]
                    lpost = self.log_post(q_u, lt)
                    depth = lpost - self.log_peak
                    inside = pri > 0
                    with np.errstate(divide="ignore"):
                        lpri = np.log(np.where(inside, pri, 1.0))
                    t[use] = np.where(inside, lpost - lpri + base, -np.inf)
                    dd[use] = depth
                    cc[use] = np.where(inside & (depth >= model.depth_supported), _SUP, _UNS)
                    uns = inside & ~(depth >= model.depth_supported)
                    e_u = np.full(q_u.shape, -np.inf)
                    if uns.any() and hasattr(self, "kde"):
                        # reflected KDE: density of the 4-fold reflected set, times 4 (as in log_post)
                        e_u[uns] = self.kde.log_density_envelope(np.c_[q_u[uns], lt[uns]]) + np.log(4.0)
                    elif uns.any():
                        e_u[uns] = self.log_peak + model.envelope_depth
                    ee[use] = np.where(inside, e_u - lpri + base, np.inf)
                terms.append(t), depths.append(dd), classes.append(cc), envs.append(ee)
        ev = integrate(np.array(terms), np.array(depths), np.array(classes), np.array(envs), model, DEPTH_VALID,
                       max_unsupported_share=max_unsupported_share, support_assumption=support_assumption,
                       assumptions=(f"branch prior: {branch_prior.describe()}", "fixed source chirp mass",
                                    "delta-Lambda~ marginalized under the analysis prior"))
        cls = np.array(classes)
        ev.detail.update(n_branch_pairs=nb * nb,
                         supported_node_pairs=int(np.sum(cls == _SUP)),
                         unsupported_node_pairs=int(np.sum(cls == _UNS)),
                         all_nodes_supported=bool(not np.any(cls == _UNS)))
        return ev

    def log_marginal(self, branches: Sequence[Branch], lambda_of_branch: Sequence[np.ndarray], m_lo: float = 1.0,
                     n_q: int = 400, return_depth: bool = False, on_floor: str = "raise",
                     branch_prior: BranchPrior = BranchPrior()):
        """See ``evaluate``. By default a curve whose unsupported nodes could carry more than 1% of the likelihood
        raises TailLikelihoodError; ``on_floor='value'`` returns the raw estimate (diagnostics only).
        ``return_depth=True`` returns (value, depth) and does not raise (the caller owns the decision)."""
        ev = self.evaluate(branches, lambda_of_branch, m_lo, n_q, branch_prior=branch_prior)
        if return_depth:
            return ev.log_l, ev.depth
        return apply_policy(ev, on_floor)


GWTC1_SHA256 = "eff59472991bb0f0fa8c1e58057093ce07b82eb4c112364e3578ba16fe54eca9"


def open_gwtc1_verified(path: str):
    """Open pinned release bytes, verify before HDF5 parsing; no caller bypass."""
    import hashlib
    from contextlib import contextmanager

    @contextmanager
    def opened():
        with open(path, "rb") as raw:
            digest = hashlib.file_digest(raw, "sha256").hexdigest()
            if digest != GWTC1_SHA256:
                raise ValueError(f"GWTC-1 SHA256 mismatch: {digest}")
            raw.seek(0)
            try:
                import h5py
            except ModuleNotFoundError as exc:
                if exc.name != 'h5py':
                    raise
                raise ImportError("GW file parsing requires h5py; install the 'observations' extra") from exc
            with h5py.File(raw, "r") as f:
                yield f
    return opened()


def load_gwtc1(path: str, waveform: str = "IMRPhenomPv2NRT_lowSpin", h0: float = 67.9,
               mc_source: float | None = None) -> tuple[GWTidalLikelihood, dict]:
    """Load GWTC-1 samples. Source-frame chirp mass: from the median distance (Hubble law, ``h0``) unless
    ``mc_source`` is given (the published value is 1.186 +- 0.001 Msun; Abbott et al. 2019, PRX 9, 011001, Table I).
    The returned info records the detector-frame chirp-mass spread and the redshift used, so the fixed-chirp-mass
    approximation can be checked (``chirp_mass_systematic``)."""
    with open_gwtc1_verified(path) as f:
        d = f[f"{waveform}_posterior"][()]
    m1d, m2d = d["m1_detector_frame_Msun"], d["m2_detector_frame_Msun"]
    q = m2d / m1d
    lt = lambda_tilde(q, d["lambda1"], d["lambda2"])
    z = h0 * float(np.median(d["luminosity_distance_Mpc"])) / C_KMS
    mc_det = chirp_mass(m1d, m2d)
    mc_src = float(np.median(mc_det)) / (1 + z) if mc_source is None else float(mc_source)
    info = dict(sha256=GWTC1_SHA256, mass_frame="source", z=z, mc_source=mc_src, n=len(q), mc_det_median=float(np.median(mc_det)),
                mc_det_std=float(np.std(mc_det)), dl_median=float(np.median(d["luminosity_distance_Mpc"])),
                dl_std=float(np.std(d["luminosity_distance_Mpc"])))
    return GWTidalLikelihood(q, lt, mc_src), info


def lambda_tilde_favata(q: np.ndarray, l1: np.ndarray, l2: np.ndarray) -> np.ndarray:
    """Independent form (Favata 2014, PRL 112, 101101, Eq. 5) in terms of eta: used only to cross-check
    ``lambda_tilde``. Convention m1 >= m2, q = m2/m1 <= 1, so sqrt(1 - 4 eta) = (m1 - m2)/M."""
    q = np.asarray(q, float)
    eta = q / (1 + q) ** 2
    d = np.sqrt(np.maximum(1 - 4 * eta, 0.0))
    return 8 / 13 * ((1 + 7 * eta - 31 * eta**2) * (l1 + l2) + d * (1 + 9 * eta - 11 * eta**2) * (l1 - l2))


def jacobian_m1m2_to_mc_q(mc: float, q: np.ndarray) -> np.ndarray:
    """|d(m1, m2)/d(Mc, q)| for m1 = Mc (1+q)^(1/5) q^(-3/5), m2 = q m1 (closed form: Mc (1+q)^(2/5) q^(-6/5))."""
    q = np.asarray(q, float)
    return mc * (1 + q) ** 0.4 * q ** -1.2


def published_flat_lt_upper(q: np.ndarray, lt: np.ndarray, q_prior: np.ndarray, level: float = 0.9,
                            seed: int = 0) -> float:
    """One-sided upper limit on Lt after the same flat-marginal-Lt reweighting as ``published_flat_lt_hpd``
    (GWTC-1 high-spin convention: 90% upper limit 686 for IMRPhenomPv2NRT; PRX 9, 031040, Sec. V)."""
    rng = np.random.default_rng(seed)
    qq = rng.choice(q_prior, 400000)
    syn = lambda_tilde(qq, rng.uniform(0, LAMBDA_MAX_PRIOR, 400000), rng.uniform(0, LAMBDA_MAX_PRIOR, 400000))
    hist, edges = np.histogram(syn, bins=600, range=(0, 6000), density=True)
    w = 1.0 / np.maximum(np.interp(lt, 0.5 * (edges[1:] + edges[:-1]), hist), 1e-300)
    i = np.argsort(lt)
    c = np.cumsum(w[i]) / w.sum()
    return float(np.interp(level, c, lt[i]))


def published_flat_lt_hpd(q: np.ndarray, lt: np.ndarray, q_prior: np.ndarray, level: float = 0.9,
                          seed: int = 0) -> tuple[float, float]:
    """HPD of Lt after reweighting to a flat *marginal* Lt prior — the convention of the published GWTC-1 summaries.

    History: the first gate divided by the exact conditional prior pi(Lt | q) and gave [50, 639] for low spin
    (published [79, 768]); dividing by the marginal prior (over q and delta-Lt) gives [102, 788], matching within the
    40 tolerance. The conditional form is the correct *likelihood*; the marginal form is only a summary convention.
    """
    rng = np.random.default_rng(seed)
    qq = rng.choice(q_prior, 400000)
    syn = lambda_tilde(qq, rng.uniform(0, LAMBDA_MAX_PRIOR, 400000), rng.uniform(0, LAMBDA_MAX_PRIOR, 400000))
    hist, edges = np.histogram(syn, bins=600, range=(0, 6000), density=True)
    w = 1.0 / np.maximum(np.interp(lt, 0.5 * (edges[1:] + edges[:-1]), hist), 1e-300)
    i = np.argsort(lt)
    x, c = lt[i], np.cumsum(w[i]) / w.sum()
    best = (0.0, np.inf)
    for lo_c in np.linspace(0, 1 - level, 800):
        lo, hi = np.interp(lo_c, c, x), np.interp(lo_c + level, c, x)
        if hi - lo < best[1] - best[0]:
            best = (float(lo), float(hi))
    return best

# Curated distribution API; generated without modifying kernels.
__all__ = ['GWTidalLikelihood', 'lambda_tilde', 'masses', 'prior_lt_given_q', 'jacobian_m1m2_to_mc_q', 'open_gwtc1_verified', 'load_gwtc1']
__api_stability__ = {'GWTidalLikelihood': 'experimental', 'lambda_tilde': 'experimental', 'masses': 'experimental', 'prior_lt_given_q': 'experimental', 'jacobian_m1m2_to_mc_q': 'experimental', 'open_gwtc1_verified': 'experimental', 'load_gwtc1': 'experimental'}
