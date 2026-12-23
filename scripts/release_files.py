"""Rebuild the generated release files: api.json, API.md, manifest.json and PUBLIC_SNAPSHOT.json.

    python scripts/release_files.py            write them (run before a release, with Python 3.12)
    python scripts/release_files.py --check    exit 1 if any of them is out of date (CI does this for version tags)

The API files come from each module's ``__all__``, ``__api_stability__``, signatures and docstrings; the source is read,
not imported. The hash lists cover every file Git tracks or would add. Ordinary development does not need this script.
"""
import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
UNHASHED = {"manifest.json", "PUBLIC_SNAPSHOT.json"}       # they hold the hashes
CORE = dict(
    assumptions="Cold barotropic EOS; spherical TOV background; slow rotation for I. Diagnostics never establish physical validation.",
    valid_domain="README.md: Domains and errors; model-supported finite pressure/enthalpy interval; class/method documentation below.",
    exceptions="ValueError/AcausalEOSError for invalid stellar input; RuntimeError on integration/census failure; I/O errors for files; unavailable composition raises explicitly. See class methods.",
    verification_status="Bounded numerical checks; experimental radial near-critical limitation; no physical calibration or inference acceptance.")
EXPERIMENTAL = dict(
    assumptions="Experimental conditional utilities; explicit priors, input provenance, independence and calibration are caller obligations. See docs/CAPABILITIES.md.",
    valid_domain="Per-symbol docstrings and docs/CAPABILITIES.md; no general scientific accuracy certificate.",
    verification_status="Synthetic and fail-closed regressions only; no new physical or observational calibration.",
    exceptions="ValueError and module-specific input/evidence/cache errors; missing files and optional engines raise. See source docstrings.")
SPECIAL_METHODS = ("__init__", "__mul__", "__truediv__", "__pow__")


def source_file(module: str) -> Path | None:
    base = SRC.joinpath(*module.split("."))
    return next((f for f in (base / "__init__.py", base.with_suffix(".py")) if f.is_file()), None)


def tree(module: str) -> ast.Module:
    return ast.parse(source_file(module).read_text(encoding="utf-8"))


def literal(module: str, name: str):
    for n in tree(module).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return ast.literal_eval(n.value)


def resolve(module: str, name: str):
    """(module, node) where a function or class is defined, following imports; node is None for a constant."""
    body = tree(module).body
    for n in body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name:
            return module, n
    for n in body:
        if isinstance(n, ast.ImportFrom) and any((a.asname or a.name) == name for a in n.names):
            original = next(a.name for a in n.names if (a.asname or a.name) == name)
            target = n.module
            if n.level:
                package = module if source_file(module).name == "__init__.py" else module.rpartition(".")[0]
                target = ".".join(package.split(".")[:len(package.split(".")) - n.level + 1] + ([n.module] if n.module else []))
            if source_file(target):
                return resolve(target, original)
    return module, None


def describe(node) -> dict:
    out = {"kind": "class" if isinstance(node, ast.ClassDef) else "function",
           "documentation": ast.get_docstring(node) or "See package unit/domain contract in README.md."}
    if isinstance(node, ast.FunctionDef):
        return dict(out, inputs=ast.unparse(node.args), output=ast.unparse(node.returns) if node.returns
                    else "unannotated; see documentation and unit contract")
    out["members"] = members = {}
    for n in node.body:
        if isinstance(n, ast.FunctionDef) and (not n.name.startswith("_") or n.name in SPECIAL_METHODS):
            members[n.name] = describe(n)
        if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and not n.target.id.startswith("_"):
            members[n.target.id] = {"kind": "field", "type": ast.unparse(n.annotation),
                                    "default": ast.unparse(n.value) if n.value else "required"}
    return out


def catalog() -> dict:
    listed = json.loads((ROOT / "api.json").read_text(encoding="utf-8"))["symbols"]
    order = list(dict.fromkeys(s.rpartition(".")[0] for s in listed))      # keep the published order; new modules last
    found = sorted(".".join(f.relative_to(SRC).with_suffix("").parts).removesuffix(".__init__") for f in SRC.rglob("*.py"))
    symbols = {}
    for module in [m for m in order if m in found] + [m for m in found if m not in order]:
        tiers = literal(module, "__api_stability__") or {}
        for name in literal(module, "__all__") or []:
            owner, node = resolve(module, name)
            entry = describe(node) if node else {"kind": "constant", "output": "See source definition and package unit contract"}
            entry.update(source=source_file(module).relative_to(ROOT).as_posix(), tier=tiers[name], owner=f"{owner}.{name}",
                         units_contract=module.split(".")[0], domain_errors="README.md: domains and errors", module=module,
                         stability=tiers[name].upper(), dependencies=["numpy", "scipy", "sympy", "mpmath", "PyYAML"])
            experimental = module.startswith(("nslike", "nsinfer", "nslab", "nslang")) or module == "nsframework.interchange"
            symbols[f"{module}.{name}"] = dict(entry, **(EXPERIMENTAL if experimental else CORE))
    return {"schema_version": 1, "api_version": "0.1", "symbols": symbols}


def markdown(api: dict) -> str:
    out = ["# API 0.1", "", "Only the following exports and listed members have compatibility commitments. Units and domain "
           "limits: README.md.", ""]
    for symbol, d in api["symbols"].items():
        out += [f"## `{symbol}` ({d['tier']})", "",
                f"```python\n{symbol}({d.get('inputs', '')})\n```" if d["kind"] == "function" else d["kind"], "",
                d.get("documentation", d["output"] if "output" in d else ""), "",
                f"Stability: {d['stability']}. Module: {d['module']}.", "",
                f"Units: README.md (module contract {d['units_contract']}).", "",
                f"Dependencies: {', '.join(d['dependencies'])}.", "", f"Assumptions: {d['assumptions']}", "",
                f"Domain: {d['valid_domain']}", "", f"Failure behavior: {d['exceptions']}", "",
                f"Verification: {d['verification_status']}", ""]
        if "members" in d:
            out += ["```json", json.dumps(d["members"], indent=2), "```", ""]
    return "\n".join(out)


def dump(data) -> str:
    return json.dumps(data, indent=2) + "\n"


def build() -> dict[str, str]:
    """{file name: text} of the four generated files."""
    api = catalog()
    texts = {"api.json": dump(api), "API.md": markdown(api)}
    git = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout
    names = sorted({f for f in git.split("\0") if f and (ROOT / f).is_file()} | set(texts) | UNHASHED)

    def sha(name: str) -> str:
        data = texts[name].encode() if name in texts else (ROOT / name).read_bytes()
        return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()      # as committed, also on Windows
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"] = {n: sha(n) for n in names if n not in UNHASHED}
    texts["manifest.json"] = dump(manifest)
    snapshot = json.loads((ROOT / "PUBLIC_SNAPSHOT.json").read_text(encoding="utf-8"))
    snapshot["inventory"] = names
    snapshot["files"] = {n: sha(n) for n in names if n != "PUBLIC_SNAPSHOT.json"}
    texts["PUBLIC_SNAPSHOT.json"] = dump(snapshot)
    return texts


def main(check: bool) -> int:
    stale = [n for n, text in build().items() if (ROOT / n).read_text(encoding="utf-8") != text]
    if check:
        print("out of date: " + ", ".join(stale) if stale else "release files are up to date")
        return int(bool(stale))
    for name, text in build().items():
        (ROOT / name).write_text(text, encoding="utf-8", newline="\n")
    print("updated: " + (", ".join(stale) or "nothing"))
    return 0


if __name__ == "__main__":
    sys.exit(main("--check" in sys.argv[1:]))
