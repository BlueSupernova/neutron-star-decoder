"""Joint likelihood across datasets with an explicit guard against double counting.

Each dataset declares an observation group (the photons or strain it analyzed). Two datasets from the same
group are alternatives, never factors of one product. Datasets that already condition on another
measurement list it in `conditions_on`; that measurement must not be added again as a separate factor.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .datasets import Dataset, REGISTRY, MEASUREMENTS
from .eos_marginal import Branch, MassPopulation, log_marginal
from .mr import MRLikelihood


class DoubleCountingError(ValueError):
    pass


def sample_fingerprint(m, r, weights=None):
    """Canonical M [Msun], R [km] content identity, independent of row order and weights.

    Equal positions with changed weights still reuse the same observations.
    Different samples do NOT establish independent observations.
    """
    data = np.column_stack((m, r)).astype("<f8")
    if weights is not None:
        data = np.column_stack((data, weights)).astype("<f8")
    if not np.isfinite(data).all():
        raise DoubleCountingError("nonfinite sample content")
    data = data[np.lexsort(tuple(data[:, k] for k in range(data.shape[1]-1, -1, -1)))]
    return hashlib.sha256(data.tobytes()).hexdigest()


def _registered(d):
    return any(d is entry for entry in (*REGISTRY.values(), *MEASUREMENTS.values()))


def _content(d):
    if not any(d is entry for entry in REGISTRY.values()):
        return set()
    from .fetch import pinned_raw_sha256, verify_standardized, cache_dir
    pin = pinned_raw_sha256(d.id)
    if not pin:
        raise DoubleCountingError(f"{d.id}: no pinned source identity")
    identities = {("raw", pin)}
    path = cache_dir() / "std" / f"{d.id}.npz"
    if path.exists():
        verify_standardized(d)
        with np.load(path) as a:
            identities.add(("samples", sample_fingerprint(a["M"], a["R"])))
    return identities


def relation(a, b) -> str:
    """Statistical relation between two candidate factors (v0.3, post-audit F05):
    'identical' (same factor id or same object), 'alternative' (analyses of the same observation group: choose one),
    'conditional' (one already conditions on the other), 'shared-measurement' (they share an underlying measurement in
    ``uses``) or 'independent'. Only 'independent' factors may be multiplied."""
    if a is b or getattr(a, "id", None) == getattr(b, "id", object()):
        return "identical"
    ga, gb = getattr(a, "group", None), getattr(b, "group", None)
    if ga is not None and ga == gb:
        return "alternative"
    if getattr(a, "id", None) in getattr(b, "conditions_on", ()) or getattr(b, "id", None) in getattr(a, "conditions_on", ()):
        return "conditional"
    if set(getattr(a, "uses", ())) & set(getattr(b, "uses", ())):
        return "shared-measurement"
    if _content(a) & _content(b):
        return "shared-content"
    if not _registered(a) or not _registered(b):
        raise DoubleCountingError("independence requires registry-verified observation identities")
    return "independent"


def check_independent(datasets: Sequence) -> None:
    """Raise DoubleCountingError unless every pair of factors is statistically independent (``relation``).

    History: v0.2 tracked ``uses`` with a ``seen[u] != d.id`` exemption, so the *same* Measurement supplied twice
    (same id) passed, and Measurements have no group, so the group check missed it too (Codex audit F05,
    ``adversarial.py`` key duplicate_measurement). v0.3 rejects repeated factor identities outright, requires every
    factor to declare non-empty ``uses`` (independence cannot be certified otherwise), and checks every pair.
    """
    items = list(datasets)
    for d in items:
        if not getattr(d, "uses", ()):
            raise DoubleCountingError(f"{getattr(d, 'id', d)!r} declares no underlying measurements ('uses'); "
                                      "independence cannot be checked")
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            rel = relation(items[i], items[j])
            if rel != "independent":
                a, b = getattr(items[i], "id", items[i]), getattr(items[j], "id", items[j])
                shared = sorted(set(getattr(items[i], "uses", ())) & set(getattr(items[j], "uses", ())))
                raise DoubleCountingError(f"{a} and {b} are {rel}" + (f" (both use {shared})" if shared else "")
                                          + "; choose one")
    for d in items:
        if not _registered(d):
            raise DoubleCountingError(f"{getattr(d, 'id', d)!r} has no registry-verified observation identity; "
                                      "register and review its sources before combining")


@dataclass
class JointLikelihood:
    datasets: Sequence[Dataset]
    likelihoods: Sequence[MRLikelihood]

    def __post_init__(self) -> None:
        if len(self.datasets) != len(self.likelihoods):
            raise ValueError("one likelihood per dataset")
        check_independent(self.datasets)
        ids = [id(lk) for lk in self.likelihoods]
        if len(set(ids)) != len(ids):
            raise DoubleCountingError("the same likelihood object is supplied for two datasets")
        fingerprints = [sample_fingerprint(lk.m, lk.r) for lk in self.likelihoods]
        if len(set(fingerprints)) != len(fingerprints):
            raise DoubleCountingError("likelihoods reuse identical standardized sample content")
        for d, lk in zip(self.datasets, self.likelihoods):
            name = getattr(lk, "name", d.id)
            from .fetch import verify_standardized, cache_dir
            verify_standardized(d)
            with np.load(cache_dir() / "std" / f"{d.id}.npz") as samples:
                expected = sample_fingerprint(samples["M"], samples["R"], samples["w"])
            weights = np.ones(len(lk.m)) if lk.weights is None else lk.weights
            if sample_fingerprint(lk.m, lk.r, weights) != expected:
                raise DoubleCountingError(f"likelihood samples do not match verified dataset {d.id!r}")
            if name != d.id:
                raise DoubleCountingError(f"likelihood {name!r} is attached to dataset {d.id!r}")

    def log_marginal(self, branches: Sequence[Branch], population: MassPopulation = MassPopulation()) -> float:
        """Sum over independent stars; each star draws its own mass from the population."""
        self.__post_init__()
        return float(sum(log_marginal(branches, like, population) for like in self.likelihoods))

    def evaluate(self, branches: Sequence[Branch], population: MassPopulation = MassPopulation(), **kw) -> list:
        """Per-factor LikelihoodEval with bounds (v0.3); the caller combines intervals explicitly."""
        self.__post_init__()
        return [log_marginal(branches, like, population, return_diagnostics=True, **kw) for like in self.likelihoods]

# Curated distribution API; generated without modifying kernels.
__all__ = ['DoubleCountingError', 'sample_fingerprint', 'relation', 'check_independent', 'JointLikelihood']
__api_stability__ = {'DoubleCountingError': 'experimental', 'sample_fingerprint': 'experimental', 'relation': 'experimental', 'check_independent': 'experimental', 'JointLikelihood': 'experimental'}
