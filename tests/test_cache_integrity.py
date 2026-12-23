"""Post-audit F07 (Codex PR #75, adversarial.py key untrusted_std_cache): derived NICER products are bound to the
pinned raw SHA256, the transform version, the column order and the weight normalization; anything else is refused.
Uses a small synthetic raw file registered under a temporary dataset id in an isolated cache (never real data)."""
import dataclasses
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from nslike import fetch  # noqa: E402
from nslike.datasets import REGISTRY  # noqa: E402


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("NSLIKE_CACHE", str(tmp_path))
    rng = np.random.default_rng(0)
    raw = tmp_path / "raw" / "syn.txt"
    raw.parent.mkdir(parents=True)
    np.savetxt(raw, np.c_[rng.normal(12.0, 0.5, 3000), rng.normal(1.4, 0.05, 3000)])
    d = dataclasses.replace(REGISTRY["J0030_Miller2019_3spot"], id="SYN_test", raw_name="syn.txt")
    monkeypatch.setitem(REGISTRY, "SYN_test", d)
    man = tmp_path / "MANIFEST.json"
    man.write_text(json.dumps({"SYN_test": {"raw_sha256": hashlib.sha256(raw.read_bytes()).hexdigest()}}))
    monkeypatch.setattr(fetch, "MANIFEST", man)
    return tmp_path, d, raw


def test_valid_cache_loads_and_forged_cache_is_refused(isolated):
    tmp, d, raw = isolated
    fetch.standardize(d, raw)
    assert abs(fetch.load("SYN_test").quantiles()["R"][1] - 12.0) < 0.05
    std = tmp / "std" / "SYN_test.npz"
    rng = np.random.default_rng(1)
    np.savez(std, M=rng.normal(1.4, 0.1, 3000), R=rng.normal(15.0, 0.2, 3000), w=np.ones(3000))   # the audit's forgery
    with pytest.raises(fetch.CacheIntegrityError, match="bytes changed"):
        fetch.load("SYN_test")
    assert abs(fetch.load("SYN_test", restandardize=True).quantiles()["R"][1] - 12.0) < 0.05


def test_missing_sidecar_stale_transform_wrong_columns_and_bad_raw(isolated, monkeypatch):
    tmp, d, raw = isolated
    fetch.standardize(d, raw)
    side = tmp / "std" / "SYN_test.json"
    meta = json.loads(side.read_text())
    side.unlink()
    with pytest.raises(fetch.CacheIntegrityError, match="sidecar"):
        fetch.load("SYN_test")
    side.write_text(json.dumps(dict(meta, transform_version="old")))
    with pytest.raises(fetch.CacheIntegrityError, match="transform"):
        fetch.load("SYN_test")
    side.write_text(json.dumps(dict(meta, columns=["M", "R"])))
    with pytest.raises(fetch.CacheIntegrityError, match="column"):
        fetch.load("SYN_test")
    raw.write_text(raw.read_text() + "11.0 1.3\n")                      # raw no longer the pinned release
    with pytest.raises(fetch.CacheIntegrityError, match="pinned"):
        fetch.standardize(d, raw)


def test_no_partial_files_left(isolated):
    tmp, d, raw = isolated
    fetch.standardize(d, raw)
    assert not [p for p in (tmp / "std").iterdir() if ".part" in p.name]
