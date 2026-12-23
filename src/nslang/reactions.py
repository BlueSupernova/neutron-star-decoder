"""NSLang reaction networks: exact conservation checks, completeness, relaxation hierarchy and observability.

For a network with material species M (non-escaping) and reactions R:
  * conservation: every reaction conserves B, Q, Le and Lmu exactly (rational arithmetic); strong reactions also
    conserve S; weak reactions change S by at most 1; nonleptonic reactions contain no leptons;
  * composition directions: d = |M| - rank(C_M), with C_M the B and Q rows restricted to M (strangeness and lepton
    numbers are not conserved by the material once neutrinos escape and weak reactions act);
  * completeness: rank of the material stoichiometry matrix equals d, so every composition direction relaxes;
  * hierarchy: ranks of the strong, strong+nonleptonic and all reactions. Each rank increment is a class of
    composition directions with its own relaxation-time scale (how many distinct relaxation classes exist);
  * observability: an observation operator H maps reaction rates r to measured quantities y = H r. The composition
    velocities it cannot see are S N_H, N_H a basis of null(H). Their dimension counts hidden directions.
Everything is exact (sympy Rational). It is bookkeeping, not rates: nothing here says how fast a reaction runs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import sympy as sp
import yaml

HERE = Path(__file__).resolve().parent
CHARGES = ("B", "Q", "S", "Le", "Lmu")


def _q(x) -> sp.Rational:
    return sp.Rational(str(Fraction(str(x)))) if x is not None else sp.Integer(0)


@dataclass
class Network:
    name: str
    species: dict[str, dict]
    reactions: dict[str, dict]
    errors: list[str] = field(default_factory=list)

    @property
    def material(self) -> list[str]:
        used = []
        for r in self.reactions.values():
            for s in r["in"] + r["out"]:
                if s not in used and not self.species[s].get("escapes"):
                    used.append(s)
        return used

    def delta(self, rname: str) -> dict[str, int]:
        r = self.reactions[rname]
        d: dict[str, int] = {}
        for s in r["in"]:
            d[s] = d.get(s, 0) - 1
        for s in r["out"]:
            d[s] = d.get(s, 0) + 1
        return d

    def charge_change(self, rname: str, q: str) -> sp.Rational:
        return sum((_q(self.species[s].get(q)) * k for s, k in self.delta(rname).items()), sp.Integer(0))

    def check(self) -> list[str]:
        errs = []
        for name, r in self.reactions.items():
            for s in r["in"] + r["out"]:
                if s not in self.species:
                    errs.append(f"{self.name}.{name}: unknown species {s}")
            if errs:
                continue
            for q in ("B", "Q", "Le", "Lmu"):
                if self.charge_change(name, q) != 0:
                    errs.append(f"{self.name}.{name}: violates {q} by {self.charge_change(name, q)}")
            dS = self.charge_change(name, "S")
            leptons = [s for s in r["in"] + r["out"] if s in ("e", "mu") or self.species[s].get("escapes")]
            if r["class"] == "strong" and dS != 0:
                errs.append(f"{self.name}.{name}: strong reaction changes S by {dS}")
            if r["class"] in ("leptonic", "nonleptonic") and abs(dS) > 1:
                errs.append(f"{self.name}.{name}: weak reaction changes S by {dS}")
            if r["class"] == "nonleptonic" and leptons:
                errs.append(f"{self.name}.{name}: nonleptonic reaction contains leptons {leptons}")
            if r["class"] == "leptonic" and not leptons:
                errs.append(f"{self.name}.{name}: leptonic reaction without leptons")
            if r["class"] not in ("strong", "leptonic", "nonleptonic"):
                errs.append(f"{self.name}.{name}: unknown class {r['class']}")
        self.errors = errs
        return errs

    def stoich(self, classes: tuple[str, ...] | None = None) -> sp.Matrix:
        mat = self.material
        cols = [n for n, r in self.reactions.items() if classes is None or r["class"] in classes]
        if not cols:
            return sp.zeros(len(mat), 1)
        return sp.Matrix([[self.delta(c).get(s, 0) for c in cols] for s in mat])

    def composition_directions(self) -> int:
        mat = self.material
        C = sp.Matrix([[_q(self.species[s].get(q)) for s in mat] for q in ("B", "Q")])
        return len(mat) - C.rank()

    def hierarchy(self) -> dict[str, int]:
        return {"strong": self.stoich(("strong",)).rank(),
                "strong+nonleptonic": self.stoich(("strong", "nonleptonic")).rank(),
                "all": self.stoich().rank()}

    def observation_matrix(self, rule) -> sp.Matrix:
        cols = list(self.reactions)
        if rule == "escaping_count":
            rows = [[sum(1 for s in self.reactions[c]["in"] + self.reactions[c]["out"]
                         if self.species[s].get("escapes")) for c in cols]]
        elif rule == "delta_S":
            rows = [[self.charge_change(c, "S") for c in cols]]
        elif isinstance(rule, list):
            rows = [[self.delta(c).get(s, 0) for c in cols] for s in rule]
        else:
            raise ValueError(f"unknown observation rule {rule}")
        return sp.Matrix(rows)

    def hidden_directions(self, rule) -> tuple[int, list[dict[str, sp.Rational]]]:
        """Composition velocities invisible to the observation: span of S N_H."""
        H = self.observation_matrix(rule)
        N = H.nullspace()
        if not N:
            return 0, []
        V = self.stoich() * sp.Matrix.hstack(*N)
        basis = V.columnspace()
        mat = self.material
        return len(basis), [{s: v[i] for i, s in enumerate(mat) if v[i] != 0} for v in basis]


def load(path: Path = HERE / "reactions.yaml") -> tuple[dict[str, Network], dict]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    species = doc["species"]
    nets: dict[str, Network] = {}
    for name, spec in doc["networks"].items():
        reactions: dict[str, dict] = {}
        for inc in spec.get("include", []):
            reactions.update(doc["networks"][inc]["reactions"])
        reactions.update(spec["reactions"])
        nets[name] = Network(name, species, reactions)
    return nets, doc["observations"]


def report(path: Path = HERE / "reactions.yaml") -> dict:
    nets, obs = load(path)
    out = {}
    for name, net in nets.items():
        errs = net.check()
        d = net.composition_directions()
        h = net.hierarchy()
        out[name] = dict(errors=errs, material=net.material, composition_directions=d, hierarchy=h,
                         complete=h["all"] == d,
                         hidden={o: dict(count=net.hidden_directions(spec["rule"])[0],
                                         basis=[{k: str(v) for k, v in b.items()}
                                                for b in net.hidden_directions(spec["rule"])[1]])
                                 for o, spec in obs.items()})
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=1))

# Curated distribution API; generated without modifying kernels.
__all__ = ['Network', 'load', 'report']
__api_stability__ = {'Network': 'experimental', 'load': 'experimental', 'report': 'experimental'}
