"""Download, hash-check and standardize released samples into a local cache (never into Git).

Cache directory: $NSLIKE_CACHE (default ~/.cache/nslike). Standardized files: <cache>/std/<id>.npz with
arrays M [Msun], R [km], w (weights; ones if equal-weight). Raw-file SHA256 values are pinned in
data/MANIFEST.json; a mismatch raises unless --record is used to create the manifest the first time.
Usage: python -m nslike.fetch [--record] [ids ...]

v0.3 (2026-11-01, post-audit F07). v0.2 ``load`` trusted any ``std/<id>.npz``: Codex showed a fabricated R ~ 15 km
cache loading as the J0030 release. Now every standardized file has a sidecar ``std/<id>.json`` binding it to the
pinned raw SHA256, the transformation version, the dataset's column order/member, the sample count, the weight
normalization and the derived file's own SHA256. ``load`` verifies all of them and raises CacheIntegrityError on
any mismatch (``restandardize=True`` rebuilds from the verified raw file instead). Downloads and derived files are
written to a temporary name and atomically renamed, so an interrupted write never leaves a valid-looking file.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .datasets import REGISTRY, Dataset
from .mr import MRLikelihood

from nsframework.resources import metadata

MANIFEST = metadata("MANIFEST.json")
TRANSFORM_VERSION = "nslike.fetch.standardize/v0.3-2026-11-01"


class CacheIntegrityError(RuntimeError):
    """A cached raw or derived product does not match its pinned provenance."""


def cache_dir() -> Path:
    return Path(os.environ.get("NSLIKE_CACHE", Path.home() / ".cache" / "nslike"))


from nsdata import sha256  # shared streaming hash; legacy name retained


def pinned_raw_sha256(dataset_id: str) -> str | None:
    if not MANIFEST.exists():
        return None
    return json.loads(MANIFEST.read_text(encoding="utf-8")).get(dataset_id, {}).get("raw_sha256")


def _atomic_replace(tmp: Path, final: Path) -> None:
    os.replace(tmp, final)


def fetch_raw(d: Dataset) -> Path:
    raw = cache_dir() / "raw" / d.raw_name
    raw.parent.mkdir(parents=True, exist_ok=True)
    if not raw.exists():
        tmp = raw.with_name(raw.name + f".part{os.getpid()}")
        try:
            urllib.request.urlretrieve(d.source_url, tmp)
            pin = pinned_raw_sha256(d.id)
            if pin and sha256(tmp) != pin:
                raise CacheIntegrityError(f"{d.id}: downloaded bytes do not match the pinned SHA256")
            _atomic_replace(tmp, raw)
        finally:
            if tmp.exists():
                tmp.unlink()
    return raw


def _sidecar(d: Dataset) -> Path:
    return cache_dir() / "std" / f"{d.id}.json"


def standardize(d: Dataset, raw: Path) -> Path:
    """Raw release -> std/<id>.npz plus a provenance sidecar; refuses an unpinned or mismatched raw file."""
    raw_digest = sha256(raw)
    pin = pinned_raw_sha256(d.id)
    if pin is not None and raw_digest != pin:
        raise CacheIntegrityError(f"{d.id}: raw SHA256 {raw_digest} does not match pinned {pin}")
    out = cache_dir() / "std" / f"{d.id}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    if d.member is None:
        arr = np.loadtxt(raw, comments="#")
    else:
        with tarfile.open(raw) as tf:
            arr = np.loadtxt(tf.extractfile(d.member))
    if arr.ndim != 2 or arr.shape[1] < len(d.columns):
        raise CacheIntegrityError(f"{d.id}: raw table has shape {arr.shape}, expected >= {len(d.columns)} columns")
    cols = {name: arr[:, i] for i, name in enumerate(d.columns)}
    w = cols.get("w", np.ones(len(arr)))
    tmp = out.with_name(out.stem + f".part{os.getpid()}.npz")
    try:
        np.savez_compressed(tmp, M=cols["M"], R=cols["R"], w=w)
        meta = dict(dataset_id=d.id, transform_version=TRANSFORM_VERSION, raw_name=d.raw_name, raw_sha256=raw_digest,
                    raw_pinned=pin is not None, member=d.member, columns=list(d.columns), n_samples=int(len(arr)),
                    weight_sum=float(np.sum(w)), derived_sha256=sha256(tmp))
        side_tmp = _sidecar(d).with_name(f"{d.id}.part{os.getpid()}.json")
        side_tmp.write_text(json.dumps(meta, indent=1) + "\n")
        _atomic_replace(tmp, out)
        _atomic_replace(side_tmp, _sidecar(d))
    finally:
        for t in (tmp, _sidecar(d).with_name(f"{d.id}.part{os.getpid()}.json")):
            if t.exists():
                t.unlink()
    return out


def verify_standardized(d: Dataset) -> dict:
    """Check std/<id>.npz against its sidecar, the pinned raw hash and the current transform. Returns the sidecar."""
    std, side = cache_dir() / "std" / f"{d.id}.npz", _sidecar(d)
    if not std.exists():
        raise FileNotFoundError(f"{std} missing; run python -m nslike.fetch {d.id}")
    if not side.exists():
        raise CacheIntegrityError(f"{d.id}: no provenance sidecar for {std.name} (made by an older or unknown process);"
                                  " rerun python -m nslike.fetch or load(..., restandardize=True)")
    meta = json.loads(side.read_text(encoding="utf-8"))
    problems = []
    if meta.get("transform_version") != TRANSFORM_VERSION:
        problems.append(f"transform {meta.get('transform_version')!r} != {TRANSFORM_VERSION!r}")
    pin = pinned_raw_sha256(d.id)
    if pin is None:
        problems.append("dataset has no pinned raw SHA256 in MANIFEST.json")
    elif meta.get("raw_sha256") != pin:
        problems.append("built from a raw file that is not the pinned release")
    if meta.get("columns") != list(d.columns) or meta.get("member") != d.member or meta.get("dataset_id") != d.id:
        problems.append("column order / archive member / id differ from the registry")
    if sha256(std) != meta.get("derived_sha256"):
        problems.append("derived file bytes changed after standardization")
    if problems:
        raise CacheIntegrityError(f"{d.id}: " + "; ".join(problems))
    return meta


def load(dataset_id: str, bw_scale: float = 1.0, n_grid: int = 512, restandardize: bool = False) -> MRLikelihood:
    d = REGISTRY[dataset_id]
    try:
        meta = verify_standardized(d)
    except (CacheIntegrityError, FileNotFoundError):
        if not restandardize:
            raise
        raw = cache_dir() / "raw" / d.raw_name
        if not raw.exists():
            raise
        standardize(d, raw)
        meta = verify_standardized(d)
    a = np.load(cache_dir() / "std" / f"{d.id}.npz")
    m, r, w = a["M"], a["R"], a["w"]
    if not (len(m) == len(r) == len(w) == meta["n_samples"]):
        raise CacheIntegrityError(f"{d.id}: array lengths differ from the recorded sample count")
    if not (np.isfinite(m).all() and np.isfinite(r).all() and np.isfinite(w).all()) or (w < 0).any():
        raise CacheIntegrityError(f"{d.id}: non-finite samples or negative weights")
    if abs(float(np.sum(w)) - meta["weight_sum"]) > 1e-9 * max(1.0, meta["weight_sum"]):
        raise CacheIntegrityError(f"{d.id}: weight normalization differs from the sidecar")
    w = None if np.all(w == 1) else w
    return MRLikelihood(d.id, m, r, w, d.prior, bw_scale=bw_scale, n_grid=n_grid)


def main(argv: list[str]) -> None:
    record = "--record" in argv
    ids = [a for a in argv if not a.startswith("--")] or list(REGISTRY)
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    for i in ids:
        d = REGISTRY[i]
        raw = fetch_raw(d)
        digest = sha256(raw)
        pinned = manifest.get(i, {}).get("raw_sha256")
        if pinned and pinned != digest:
            raise CacheIntegrityError(f"{i}: SHA256 {digest} does not match pinned {pinned}")
        std = standardize(d, raw)
        like = load(i)
        q = like.quantiles()
        manifest[i] = dict(raw_sha256=digest, raw_bytes=raw.stat().st_size, url=d.source_url, member=d.member,
                           n_samples=int(len(like.m)), n_eff=like.kde.n_eff, R_16_50_84=q["R"], M_16_50_84=q["M"],
                           published_R=list(d.published_r))
        print(i, "R", np.round(q["R"], 3), "published", d.published_r, "n_eff", round(like.kde.n_eff))
    if record or not MANIFEST.exists():
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])

# Curated distribution API; generated without modifying kernels.
__all__ = ['CacheIntegrityError', 'cache_dir', 'fetch_raw', 'standardize', 'verify_standardized', 'load']
__api_stability__ = {'CacheIntegrityError': 'experimental', 'cache_dir': 'experimental', 'fetch_raw': 'experimental', 'standardize': 'experimental', 'verify_standardized': 'experimental', 'load': 'experimental'}
