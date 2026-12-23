"""Support and tail guard for KDE-based likelihoods (v0.3, 2026-11-01; post-audit F01/F02).

A KDE built from posterior samples is only trustworthy where the samples are. Far outside them it returns a fixed
numerical floor (``kde.LOG_FLOOR``), which is a property of the code, not of the data.

History (kept): v0.2 classified a whole EOS curve by its *maximum* depth (KDE log density minus its peak). Codex
audit F02 (PR #75, ``tail-mass-probe.py``) showed this labels a curve ``valid`` when 99.6% of its integral comes from
points far below the calibrated depth, because one point touches the peak. v0.3 instead classifies every quadrature
node and bounds the *integrated* contribution of each class:

* ``supported`` nodes (KDE depth >= the calibrated supported depth): the true log density lies within
  [est - err_pos(d), est - err_neg(d)] of the KDE estimate, with err from ``DepthErrorModel`` (relative to the error
  at the posterior peak, which is common to every curve of one likelihood and cancels in ratios);
* ``unsupported`` nodes (deeper than calibrated, or outside the released analysis-prior support): no estimate is
  trusted. The lower bound uses 0; the upper bound uses the envelope density peak * exp(envelope_depth)
  (assumption A-ENV, see ``depth_calibration.py``). With ``support_assumption='none'`` the upper bound is +inf;
* ``zero`` nodes: exact zeros of the model (a mass not realized by the EOS, an excluded parameter region).

Per evaluation the result carries ``log_l`` (the KDE estimate, unchanged from v0.2), ``log_l_lower``/``log_l_upper``,
the share of the upper bound carried by unsupported nodes and by nodes deeper than the valid depth, and a status:

* ``valid``  unsupported share of the upper bound <= max_unsupported_share and half-width
             (upper - lower) / 2 <= valid_halfwidth (0.1 nats, the tolerance of the original validated scope);
* ``tail``   unsupported share <= max_unsupported_share, larger half-width: usable *only* with its interval;
* ``floor``  unsupported nodes may carry more than max_unsupported_share: no defensible value.

Declared assumptions (recorded in every evaluation): A-CAL (synthetic calibration shapes bound the real-product KDE
errors at matching n_eff and bandwidth) and A-ENV (the envelope density bounds the true density where samples are
absent). Neither is a theorem. ``nsinfer.guarded_log_evidence`` consumes the intervals.

v0.4 (2026-11-01, final-audit F02, Codex PR #78). Codex built two curves on a thin curved annulus that are both
``valid`` with a 0.088-nat half-width while their likelihood ratio is wrong by 34.09 nats, a rare unsampled island
that exceeds the A-ENV envelope by 16.08 nats, and an entirely out-of-prior GW curve labeled ``valid`` with interval
[-inf, +inf]. Consequences, kept as code rules:

* ``status`` (valid / tail / floor) is a *support diagnostic* only. Every evaluation now also carries
  ``certification``:
    - ``exact``                  every contributing node is an exact likelihood (plain callable, no estimator), or the
                                 result is a demonstrated exact zero (no node can contribute: upper bound -inf);
    - ``assumption-conditional`` at least one contributing node relies on A-CAL / A-ENV / the generic depth model.
                                 Its interval is an assumption-conditional diagnostic, NOT a conservative certificate;
    - ``uncertified``            the upper bound is infinite or unsupported nodes may dominate (status floor).
  Only ``exact`` is accepted by the default evidence gate (``nsinfer.guarded_log_evidence``). There is no caller-
  supplied way to upgrade a KDE likelihood: a product-specific certificate would need a reviewed code change.
  ``exact`` is a pointwise statement: it never certifies the outer integral over the prior. Since nsinfer v0.5
  (Codex PR #80) acceptance also needs an independent ``nsinfer.IntegrationReference``.
* Exact zero: a log-likelihood estimate of -inf is an exact zero only when the *upper* bound is also -inf. An estimate
  of -inf with an infinite upper bound (e.g. every node outside the analysis prior) is ``floor`` / ``uncertified``;
  v0.3 labeled it ``valid``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

VALID, TAIL, FLOOR = "valid", "tail", "floor"
STATUSES = (VALID, TAIL, FLOOR)
# v0.4 certification states, ordered from strongest to weakest (``worst_certification`` combines factors)
CERT_EXACT, CERT_CONDITIONAL, CERT_NONE = "exact", "assumption-conditional", "uncertified"
CERTIFICATIONS = (CERT_EXACT, CERT_CONDITIONAL, CERT_NONE)


def worst_certification(certs) -> str:
    """Weakest certification among factors of one product likelihood (unknown strings raise)."""
    cs = [str(c) for c in certs]
    bad = sorted(set(cs) - set(CERTIFICATIONS))
    if bad:
        raise ValueError(f"unknown certification value(s) {bad}; allowed {CERTIFICATIONS}")
    return max(cs, key=CERTIFICATIONS.index) if cs else CERT_NONE
from nsframework.resources import metadata

MODEL_FILE = metadata("depth_error_model.json")

# Node classes (internal)
_SUP, _UNS, _ZERO = 0, 1, 2


class TailLikelihoodError(RuntimeError):
    """Raised when a caller asks for a value that would only be a KDE floor."""


class UncalibratedEstimatorError(ValueError):
    """The density estimator is outside the sample-size / bandwidth range of the depth calibration."""


@dataclass(frozen=True)
class LikelihoodEval:
    log_l: float
    depth: float
    status: str
    log_l_lower: float = float("nan")
    log_l_upper: float = float("nan")
    unsupported_share: float = float("nan")   # share of the upper bound from unsupported nodes
    deep_share: float = float("nan")          # share of the upper bound from nodes below depth_valid (incl. unsupp.)
    assumptions: tuple = ()
    detail: dict = field(default_factory=dict, compare=False)
    certification: str = CERT_NONE            # v0.4: exact | assumption-conditional | uncertified (see module doc)

    def __post_init__(self) -> None:
        if self.certification not in CERTIFICATIONS:
            raise ValueError(f"unknown certification {self.certification!r}; allowed {CERTIFICATIONS}")

    @property
    def certified(self) -> bool:
        """True only for exact likelihoods / exact zeros; a ``valid`` KDE result is NOT certified."""
        return self.certification == CERT_EXACT

    def __iter__(self):  # allows ``value, depth = like.log_marginal(..., return_depth=True)`` style unpacking
        yield self.log_l
        yield self.depth

    @property
    def half_width(self) -> float:
        return 0.5 * (self.log_l_upper - self.log_l_lower)


@lru_cache(maxsize=1)
def _model_table() -> dict:
    return json.loads(MODEL_FILE.read_text())


@dataclass(frozen=True)
class DepthErrorModel:
    """Asymmetric pointwise log-density error by depth bin, from ``nslike/data/depth_error_model.json``.

    ``for_estimator(n_eff, bw_scale)`` picks the calibration at the largest calibrated n <= n_eff (errors shrink with
    n, so this is conservative) and the exact bandwidth scale; anything else raises UncalibratedEstimatorError.
    """
    bins: tuple            # ((lo, hi), ...) depth intervals, hi first
    err_pos: tuple         # est - true can be at most err_pos (KDE too high)
    err_neg: tuple         # ... and at least err_neg (KDE too low), both relative to the peak error
    depth_supported: float
    envelope_depth: float
    peak_offset: float
    n_eff: int
    bw_scale: float
    source: str = ""

    @classmethod
    def for_estimator(cls, n_eff: float, bw_scale: float) -> "DepthErrorModel":
        tab = _model_table()["models"]
        cands = [t for t in tab.values() if abs(t["bw_scale"] - bw_scale) < 1e-12 and t["n_eff"] <= n_eff]
        if not cands:
            raise UncalibratedEstimatorError(
                f"no depth calibration for n_eff={n_eff:.0f}, bw_scale={bw_scale} (calibrated n_eff >= "
                f"{min(t['n_eff'] for t in tab.values())}, bw_scale in "
                f"{sorted({t['bw_scale'] for t in tab.values()})}); run nslike/validation/depth_calibration.py")
        t = max(cands, key=lambda t: t["n_eff"])
        return cls(tuple(tuple(b) for b in t["bins"]), tuple(t["err_pos"]), tuple(t["err_neg"]),
                   t["depth_supported"], t["envelope_depth"], t["peak_offset_max_abs"], t["n_eff"], t["bw_scale"],
                   source=f"{MODEL_FILE.name}[{t['n_eff']}|{t['bw_scale']}]")

    @classmethod
    def generic(cls, depth_valid: float, depth_floor: float, err_valid: float = 0.1, err_tail: float = 2.0,
                envelope_depth: float | None = None) -> "DepthErrorModel":
        """For likelihood objects that expose only ``depth_valid``/``depth_floor`` (no calibration): a deliberately
        coarse two-bin model (err_valid above depth_valid, err_tail down to depth_floor, unsupported below)."""
        env = depth_floor + err_tail if envelope_depth is None else envelope_depth
        return cls(((depth_valid, np.inf), (depth_floor, depth_valid)), (err_valid, err_tail), (-err_valid, -err_tail),
                   depth_floor, env, 0.0, 0, 1.0, source="generic two-bin (uncalibrated object)")

    def errors(self, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(err_pos, err_neg) per node; NaN where unsupported."""
        d = np.asarray(depth, float)
        ep, en = np.full(d.shape, np.nan), np.full(d.shape, np.nan)
        for (lo, hi), p, n in zip(self.bins, self.err_pos, self.err_neg):
            sel = (d > lo) & (d <= hi) & (d >= self.depth_supported)
            ep[sel], en[sel] = p, n
        return ep, en


def classify(depth: float, depth_valid: float, depth_floor: float) -> str:
    """v0.2 curve-level classification by maximum depth (kept for diagnostics and backward compatibility only; it is
    *not* sufficient for an integral — see ``integrate``)."""
    if not np.isfinite(depth) or depth < depth_floor:
        return FLOOR
    return VALID if depth >= depth_valid else TAIL


def integrate(log_terms: np.ndarray, depth: np.ndarray, node_class: np.ndarray, log_env_terms: np.ndarray,
              model: DepthErrorModel, depth_valid: float, max_unsupported_share: float = 0.01,
              valid_halfwidth: float = 0.1, support_assumption: str = "envelope",
              assumptions: tuple = ()) -> LikelihoodEval:
    """Combine quadrature nodes into a likelihood with integrated support bounds.

    log_terms: log of (integrand x quadrature weight) at each node from the estimator (any shape, flattened);
    depth: KDE depth at each node (NaN for exact-likelihood nodes with no depth); node_class: _SUP/_UNS/_ZERO;
    log_env_terms: log of (envelope density / prior x quadrature weight) at each node (used for unsupported nodes).
    """
    if support_assumption not in ("envelope", "none"):
        raise ValueError(support_assumption)
    shapes = [np.shape(a) for a in (log_terms, depth, node_class, log_env_terms)]
    if any(shape != shapes[0] for shape in shapes):
        raise ValueError("node arrays must have identical shapes")
    if not np.issubdtype(np.asarray(node_class).dtype, np.integer):
        raise ValueError("node_class must have integer dtype (booleans are invalid)")
    t = np.asarray(log_terms, float).ravel()
    d = np.asarray(depth, float).ravel()
    c = np.asarray(node_class).ravel()
    env = np.asarray(log_env_terms, float).ravel()
    if not (t.size == d.size == c.size == env.size) or not t.size:
        raise ValueError("nonempty node arrays must have equal sizes")
    if not np.isin(c, (_SUP, _UNS, _ZERO)).all():
        raise ValueError("unknown likelihood node class")
    active = c != _ZERO
    if np.isposinf(t[active]).any():
        raise ValueError("positive-infinite log-likelihood at a contributing node")
    if np.isnan(t[c != _ZERO]).any():
        raise ValueError("NaN log-likelihood at a supported or unsupported node")
    sup, uns = c == _SUP, c == _UNS
    ep, en = model.errors(d)
    ep = np.where(np.isnan(d) & sup, 0.0, ep)   # exact likelihood nodes: no estimator error
    en = np.where(np.isnan(d) & sup, 0.0, en)
    # a node classified supported but outside the calibrated bins is unsupported
    moved = sup & np.isnan(ep)
    sup, uns = sup & ~moved, uns | moved
    if np.isnan(env[uns]).any():
        raise ValueError("NaN support envelope at an unsupported node")
    if (not np.isfinite(ep[sup]).all() or not np.isfinite(en[sup]).all()
            or np.any(ep[sup] < en[sup])):
        raise ValueError("invalid calibrated log-density error interval")
    with np.errstate(invalid="ignore"):
        lo_terms = np.where(sup, t - ep, -np.inf)
        up_sup = np.where(sup, t - en, -np.inf)
        if support_assumption == "none":
            up_uns = np.where(uns, np.inf, -np.inf)
        else:
            up_uns = np.where(uns, np.maximum(np.where(np.isfinite(t), t, -np.inf), env), -np.inf)
    val_terms = np.where(c != _ZERO, t, -np.inf)
    value = float(logsumexp(val_terms)) if np.isfinite(val_terms).any() else -np.inf
    lower = float(logsumexp(lo_terms)) if np.isfinite(lo_terms).any() else -np.inf
    up_all = np.concatenate([up_sup, up_uns])
    if np.isposinf(up_all).any():
        upper, uns_share = np.inf, 1.0
    elif np.isfinite(up_all).any():
        upper = float(logsumexp(up_all))
        uns_share = float(np.exp(logsumexp(up_uns) - upper)) if np.isfinite(up_uns).any() else 0.0
    else:
        upper, uns_share = -np.inf, 0.0
    deep = np.where(np.isnan(d), False, d < depth_valid)
    if np.isfinite(upper):
        deep_terms = np.concatenate([np.where(sup & deep, up_sup, -np.inf), up_uns])
        deep_share = float(np.exp(logsumexp(deep_terms) - upper)) if np.isfinite(deep_terms).any() else 0.0
    else:
        deep_share = 1.0 if np.isposinf(upper) else 0.0
    fin = np.isfinite(d) & (c != _ZERO)
    depth_max = float(np.max(d[fin])) if fin.any() else (float("nan") if (c != _ZERO).any() else -np.inf)
    # CAR-04: an estimator or assumed envelope cannot establish an exact zero.
    contributing = c != _ZERO
    estimated = contributing & ~np.isnan(d)
    exact_zero = (np.isneginf(value) and np.isneginf(upper)
                  and not estimated.any() and not uns.any())
    if exact_zero:
        status = VALID                       # exact zero: no node can contribute
    elif uns_share > max_unsupported_share or not np.isfinite(upper):
        status = FLOOR
    elif 0.5 * (upper - lower) <= valid_halfwidth:
        status = VALID
    else:
        status = TAIL
    if exact_zero:
        cert = CERT_EXACT
    elif status == FLOOR or not np.isfinite(upper):
        cert = CERT_NONE
    elif estimated.any() or uns.any():
        cert = CERT_CONDITIONAL
    else:
        cert = CERT_EXACT
    return LikelihoodEval(value, depth_max, status, lower, upper, uns_share, deep_share,
                          tuple(assumptions) + (f"A-CAL[{model.source}]",
                                                "A-ENV" if support_assumption == "envelope" else "no-envelope"),
                          dict(n_nodes=int((c != _ZERO).sum()), n_unsupported=int(uns.sum()),
                               n_estimated=int(estimated.sum()), exact_zero=bool(exact_zero),
                               support_assumption=support_assumption, peak_offset=model.peak_offset),
                          certification=cert)


def apply_policy(ev: LikelihoodEval, on_floor: str) -> float:
    """on_floor: 'raise' (default everywhere), 'nan' (return NaN so sums propagate the problem) or 'value'."""
    if ev.status == FLOOR:
        if on_floor == "raise":
            raise TailLikelihoodError(
                f"unsupported nodes could carry {ev.unsupported_share:.3g} of this likelihood (depth {ev.depth:.1f});"
                f" the value {ev.log_l:.1f} is not a defensible likelihood")
        if on_floor == "nan":
            return float("nan")
        if on_floor != "value":
            raise ValueError(on_floor)
    return ev.log_l

# Curated distribution API; generated without modifying kernels.
__all__ = ['LikelihoodEval', 'DepthErrorModel', 'TailLikelihoodError', 'UncalibratedEstimatorError', 'integrate', 'classify', 'worst_certification']
__api_stability__ = {'LikelihoodEval': 'experimental', 'DepthErrorModel': 'experimental', 'TailLikelihoodError': 'experimental', 'UncalibratedEstimatorError': 'experimental', 'integrate': 'experimental', 'classify': 'experimental', 'worst_certification': 'experimental'}
