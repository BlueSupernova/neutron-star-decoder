"""Typed EOS registry checks for capabilities, composition, crust and domains."""
from __future__ import annotations

import hashlib
from functools import lru_cache

import numpy as np
from pathlib import Path

from nsframework.resources import metadata

REGISTRY_FILE = metadata("eos_registry.yaml")
SHARED = REGISTRY_FILE.parents[1]
USES = ("structure", "composition", "crust_reservoir", "hot")
NON_WAIVABLE = ("R0", "R6", "R7")
REQUIRED = ("family", "functional", "kind", "provenance", "calibration", "usable_for", "blocked", "validity", "crust",
            "composition", "status")


class ProhibitedCombination(ValueError):
    pass


class InvalidRequestError(ProhibitedCombination):
    """A requested temperature / density is not a finite number in the physical domain (never waivable)."""


class RegistryError(ValueError):
    """The registry file itself is malformed (missing or mistyped fields)."""


@lru_cache(maxsize=1)
def load() -> dict:
    import yaml
    reg = yaml.safe_load(REGISTRY_FILE.read_text(encoding="utf-8"))
    validate_registry(reg)
    return reg


def validate_registry(reg: dict) -> None:
    models = reg.get("models", {})
    crusts = set(reg.get("crusts", []))
    for k, m in models.items():
        missing = [f for f in REQUIRED if f not in m]
        if missing:
            raise RegistryError(f"{k}: missing fields {missing}")
        if not isinstance(m["usable_for"], list) or any(u not in USES for u in m["usable_for"]):
            raise RegistryError(f"{k}: usable_for must be a list drawn from {USES}")
        if not isinstance(m["blocked"], dict) or any(u not in USES for u in m["blocked"]):
            raise RegistryError(f"{k}: blocked must map capabilities in {USES} to reasons")
        both = set(m["usable_for"]) & set(m["blocked"])
        if both:
            raise RegistryError(f"{k}: {sorted(both)} both usable and blocked")
        v = m["validity"]
        for f in ("n_max_fm3", "t_max_mev"):
            if not isinstance(v.get(f), (int, float)):
                raise RegistryError(f"{k}: validity.{f} must be a number")
        if m["crust"] not in crusts and m["crust"] != "from_base":
            raise RegistryError(f"{k}: crust {m['crust']!r} not in the declared crust list")
        if m["crust"] == "from_base" and not m.get("base_required"):
            raise RegistryError(f"{k}: crust 'from_base' requires base_required: true")


def model(model_id: str) -> dict:
    reg = load()["models"]
    if model_id not in reg:
        raise ProhibitedCombination(f"unregistered model {model_id!r}; add it to {REGISTRY_FILE.name} first")
    return reg[model_id]


def file_identity(path: str | Path) -> str | None:
    """Registry ID whose provenance sha256 matches this file's bytes (None if no registered file matches)."""
    h = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    for k, m in load()["models"].items():
        if m["provenance"].get("sha256") == h:
            return k
    return None


def _is_real(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _check_domain(temperature_mev, n_max_fm3) -> None:
    """v0.4 (F04): physical-domain validation of numeric requests (not waivable)."""
    if not _is_real(temperature_mev) or not np.isfinite(temperature_mev) or temperature_mev < 0:
        raise InvalidRequestError(f"temperature_mev must be a finite number >= 0, got {temperature_mev!r}")
    if n_max_fm3 is not None and (not _is_real(n_max_fm3) or not np.isfinite(n_max_fm3) or n_max_fm3 <= 0):
        raise InvalidRequestError(f"n_max_fm3 must be a finite number > 0, got {n_max_fm3!r}")


def check_combination(core: str, crust: str | None = None, composition_from: str | None = None,
                      temperature_mev: float = 0.0, validation_data: tuple[str, ...] = (),
                      description: str = "", waivers: dict[str, str] | None = None, *, use: str = "structure",
                      base: str | None = None, n_max_fm3: float | None = None) -> list[str]:
    """Return the list of waived violations; raise ProhibitedCombination for any unwaived one.

    ``use``: the capability requested (structure | composition | crust_reservoir | hot). A ``composition_from``
    argument implies at least a composition use. ``waivers`` maps a rule id to a written reason (>= 15 characters),
    which is returned so it is printed with results; R0, R6 and R7 cannot be waived.
    """
    if use not in USES:
        raise ValueError(f"use must be one of {USES}")
    _check_domain(temperature_mev, n_max_fm3)
    waivers = waivers or {}
    m = model(core)
    problems: list[tuple[str, str]] = []
    uses = {use} | ({"composition"} if composition_from is not None else set())
    for u in sorted(uses):
        if u not in m["usable_for"]:
            why = m["blocked"].get(u, "not declared usable")
            problems.append(("R0", f"{core} is not usable for {u}: {why}"))
    # R6 base resolution
    base_m = None
    if m.get("base_required"):
        if base is None:
            problems.append(("R6", f"{core} requires a declared base model (none given)"))
        else:
            try:
                base_m = model(base)
            except ProhibitedCombination as e:
                problems.append(("R6", str(e)))
            else:
                if "structure" not in base_m["usable_for"]:
                    problems.append(("R6", f"base {base} is not usable for structure: "
                                           f"{base_m['blocked'].get('structure', 'not declared usable')}"))
                if base_m.get("base_required"):
                    problems.append(("R6", f"base {base} is itself a parametrization"))
    elif base is not None:
        problems.append(("R6", f"{core} takes no base model (got {base!r})"))
    # R1 crust (exact)
    want = m["crust"]
    if want == "from_base":
        want = base_m["crust"] if base_m is not None else None
    if crust is not None:
        if want is None:
            problems.append(("R1", f"{core}: crust {crust!r} cannot be checked without a resolved base"))
        elif crust != want:
            problems.append(("R1", f"{core} declares crust {want!r}, got {crust!r}"))
    # R2 temperature
    tmax = float(m["validity"]["t_max_mev"])
    if temperature_mev > tmax:
        problems.append(("R2", f"{core} is valid to T = {tmax} MeV, requested {temperature_mev} MeV"))
    # R3 composition: exact functional equality (resolved through the base)
    if composition_from is not None:
        src = model(composition_from) if composition_from in load()["models"] else None
        if src is None:
            problems.append(("R3", f"composition source {composition_from!r} is unregistered"))
        else:
            mine = m["functional"] if m["functional"] != "none" else (base_m["functional"] if base_m else "none")
            if src["functional"] == "none" or mine == "none" or src["functional"] != mine:
                problems.append(("R3", f"composition from {composition_from!r} (functional {src['functional']!r}) "
                                       f"with structure from {core!r} (functional {mine!r})"))
            if "composition" not in src["usable_for"]:
                problems.append(("R0", f"{composition_from} is not usable for composition: "
                                       f"{src['blocked'].get('composition', 'not declared usable')}"))
    # R4 calibration reuse
    cal = " ".join(m.get("calibration", [])).lower()
    for v in validation_data:
        if v.lower() in cal:
            problems.append(("R4", f"{v!r} is calibration data of {core}; it cannot validate it"))
    # R5 labels
    if "not-QCD" in m.get("tags", []) and any(w in description.lower() for w in ("qcd", "lattice")):
        problems.append(("R5", f"{core} is tagged not-QCD"))
    # R7 density domain
    if n_max_fm3 is not None:
        lim = float(m["validity"]["n_max_fm3"])
        if n_max_fm3 > lim:
            problems.append(("R7", f"{core} is valid to n_B = {lim} fm^-3, requested {n_max_fm3}"))
    out, errors = [], []
    for rule, msg in problems:
        reason = waivers.get(rule)
        if rule in NON_WAIVABLE or reason is None:
            errors.append(f"{rule}: {msg}" + (" (rule not waivable)" if reason and rule in NON_WAIVABLE else ""))
        elif len(reason.strip()) < 15:
            errors.append(f"{rule}: waiver reason too short to be scientific: {reason!r}")
        else:
            out.append(f"{rule} waived: {msg} (reason: {reason})")
    if errors:
        raise ProhibitedCombination("; ".join(errors))
    return out

# Curated distribution API; generated without modifying kernels.
__all__ = []
__api_stability__ = {}
