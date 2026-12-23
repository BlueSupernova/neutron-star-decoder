"""Deliberate errors: each entry breaks one formula, constant or guard, and the named test file must then fail.

Run them all (about a minute on four cores):   python tests/mutants.py
Run some of them:                                 python tests/mutants.py tide_interface units_kB

Each error is applied to a temporary copy; the working tree is never changed. The unmodified copy is tested first, so a
test that fails for another reason cannot count as a catch. When you change a line listed here, update the entry; when
you add a formula or a guard, add an entry. ``test_mutants.py`` checks in the normal suite that every entry still applies.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
Mutant = namedtuple("Mutant", "id file old new breaks tests")

MUTANTS = [Mutant(*m) for m in [
    ("tov_mass", "nsstruct/__init__.py",
     'out = [drdh, 4 * np.pi * r * r * e * drdh,',
     'out = [drdh, 4.04 * np.pi * r * r * e * drdh,',
     "TOV dm/dr 1% high", "test_physics_structure.py"),
    ("tide_surface", "nsstruct/__init__.py",
     '        y -= 4 * np.pi * r**3 * eos.surface_eps * MEVFM3_TO_KM2 / m',
     '        pass',
     "self-bound surface tidal term dropped", "test_physics_structure.py"),
    ("tide_interface", "nsstruct/__init__.py",
     '            state[2] -= 4 * np.pi',
     '            state[2] += 4 * np.pi',
     "tidal jump at a phase transition has the wrong sign", "test_physics_structure.py"),
    ("inertia_factor", "nsstruct/__init__.py",
     'dudr = 16 * np.pi',
     'dudr = 8 * np.pi',
     "Hartle frame-dragging source halved", "test_physics_structure.py"),
    ("inertia_unit", "nsstruct/__init__.py",
     'MSUN_KM2_TO_GCM2 = M_SUN_G * 1e10',
     'MSUN_KM2_TO_GCM2 = M_SUN_G * 2e10',
     "moment of inertia doubled", "test_physics_structure.py"),
    ("layer_inertia", "nsstruct/__init__.py",
     'dkdr = (8 * np.pi / 3)',
     'dkdr = (4 * np.pi / 3)',
     "crust/core moment of inertia halved", "test_physics_structure.py"),
    ("love_low_c", "nsstruct/__init__.py",
     'return (2 - y) / (2 * (y + 3))',
     'return (2 - y) / (y + 3)',
     "Newtonian k2 limit doubled", "test_physics_structure.py"),
    ("i_love", "nsstruct/__init__.py",
     'np.exp(1.47 + 0.0817 * x',
     'np.exp(1.47 - 0.0817 * x',
     "I-Love fit coefficient sign flipped", "test_physics_structure.py"),
    ("profile_phi", "nsstruct/__init__.py",
     '* np.exp(-hs)',
     '* np.exp(hs)',
     "gravitational redshift profile inverted", "test_physics_structure.py"),
    ("max_mass", "nsstruct/__init__.py",
     'top = max(seq.branches, key=lambda b: b.m_hi) if',
     'top = min(seq.branches, key=lambda b: b.m_hi) if',
     "max_mass returns the smallest branch maximum", "test_physics_structure.py"),
    ("stable_branches", "nsstruct/__init__.py",
     '        if b.mass > a.mass and',
     '        if b.mass < a.mass and',
     "stable and unstable branches swapped", "test_physics_structure.py"),
    ("census_complete", "nsstruct/branches.py",
     'seq.status = CensusStatus(not hard,',
     'seq.status = CensusStatus(True,',
     "incomplete census reported as converged", "test_physics_structure.py"),
    ("ambiguous_mass", "nsstruct/branches.py",
     '        if len(sols) > 1:',
     '        if False:',
     "twin-star ambiguity no longer raised", "test_physics_structure.py"),
    ("extrema", "nsstruct/branches.py",
     'out.append((i_ext, "max"))\n                direction',
     'out.append((i_ext, "min"))\n                direction',
     "mass maxima labeled minima", "test_physics_structure.py"),
    ("radial_eq", "nsstruct/radial.py",
     'apx0=(-4 * pp + pp**2',
     'apx0=(4 * pp + pp**2',
     "sign error in the radial pulsation equation", "test_physics_structure.py"),
    ("radial_rapid", "nsstruct/radial.py",
     '            xn = xi - dp / (r * pp_in) + dp / (r * pp_out)',
     '            xn = xi',
     "rapid phase conversion treated as slow", "test_physics_structure.py"),
    ("layers_iface", "nsstruct/profiles.py",
     'eps_inner=float(e_out + de)',
     'eps_inner=float(e_out - de)',
     "density jump inverted at interface", "test_physics_structure.py"),
    ("baryon_number", "nsstruct/profiles.py",
     'return tot * 1e54',
     'return tot * 1e45',
     "baryon number wrong by 1e9", "test_physics_structure.py"),
    ("read_crust", "nseos/__init__.py",
     '3.99874e-8, 1.35692',
     '3.99874e-8, 1.45692',
     "published crust coefficient altered", "test_physics_structure.py"),
    ("read_p1", "nseos/__init__.py",
     'rho1, rho2 = 10**14.7, 10**15.0',
     'rho1, rho2 = 10**14.9, 10**15.0',
     "Read et al. dividing density altered", "test_physics_inputs.py"),
    ("causal_trunc", "nseos/__init__.py",
     'ok = cs2 <= 1.0',
     'ok = cs2 <= 9.0',
     "superluminal polytropes no longer truncated", "test_physics_inputs.py"),
    ("plateau", "nseos/__init__.py",
     '    if not cuts:\n',
     '    if True:\n        p = p * (1 + 1e-9 * np.arange(len(p)))\n',
     "Maxwell plateau smeared into a smooth EOS", "test_physics_structure.py"),
    ("css_mu", "nseos/__init__.py",
     'mu_t = (e_t + p_t) / n_t',
     'mu_t = (e_t - p_t) / n_t',
     "chemical potential at the transition wrong", "test_physics_inputs.py"),
    ("consistency", "nseos/__init__.py",
     'report["passes"] = (report["monotonic_n"]',
     'report["passes"] = True or (report["monotonic_n"]',
     "thermodynamic consistency check always passes", "test_physics_inputs.py"),
    ("compose_col", "nseos/__init__.py",
     'e = (rows[:, 9] + 1.0)',
     'e = (rows[:, 8] + 1.0)',
     "CompOSE reader takes the free-energy column as energy", "test_physics_inputs.py"),
    ("registry", "nseos/registry.py",
     '    if errors:\n        raise ProhibitedCombination',
     '    if False:\n        raise ProhibitedCombination',
     "registry prohibits nothing", "test_physics_inputs.py"),
    ("units_G", "nsunits/__init__.py",
     'G_CGS = 6.67430e-8',
     'G_CGS = 6.77430e-8',
     "gravitational constant 1.5% high", "test_physics_inputs.py"),
    ("units_kB", "nsunits/__init__.py",
     'K_B_MEV = 8.617333262e-11',
     'K_B_MEV = 8.617333262e-10',
     "Boltzmann constant x10", "test_physics_inputs.py"),
    ("units_GF", "nsunits/__init__.py",
     'G_F_MEV2 = 1.1663787e-11',
     'G_F_MEV2 = 1.1663787e-5',
     "Fermi constant left in GeV^-2", "test_physics_inputs.py"),
    ("nscheck_sign", "nscheck/__init__.py",
     'sp.simplify(mu * sp.diff(p_expr, mu) - p_expr)',
     'sp.simplify(mu * sp.diff(p_expr, mu) + p_expr)',
     "eps = mu n + P", "test_physics_inputs.py"),
    ("nscheck_resid", "nscheck/__init__.py",
     'return (eps + p - mu * n) / eps',
     'return 0 * eps',
     "first-law residual always zero", "test_physics_inputs.py"),
    ("gw_lt", "nslike/gw.py",
     'a = 16 / 13 * (m1 + 12 * m2) * m1**4',
     'a = 16 / 13 * (m1 + 11 * m2) * m1**4',
     "Lambda-tilde coefficient", "test_physics_inputs.py"),
    ("gw_prior", "nslike/gw.py",
     'out = np.where(lt < small, lt / (big * small), 1.0 / big)',
     'out = np.where(lt < small, lt / (big * small), 2.0 / big)',
     "GW tidal prior density", "test_physics_inputs.py"),
    ("prior_inv", "nslike/priors.py",
     'return np.where(self.support(m, r), -np.log(m), -np.inf)',
     'return np.where(self.support(m, r), 3*np.log(m), -np.inf)',
     "Illinois-Maryland prior Jacobian", "test_synthetic.py"),
    ("kde_bw", "nslike/kde.py",
     'self.n_eff ** (-1.0 / 6.0)',
     'self.n_eff ** (-1.0 / 12.0)',
     "KDE bandwidth rule", "test_notch.py"),
    ("overlap", "nslike/combine.py",
     '            if rel != "independent":',
     '            if False:',
     "double-counting guard off", "test_postaudit_likelihood.py"),
    ("certify", "nslike/certify.py",
     'float(hw), budget, sup, False, conv',
     'float(hw), budget, sup, True, conv',
     "withdrawn certificate accepts again", "test_certify.py"),
    ("lab_gauss", "nslab/__init__.py",
     'result = float(-0.5 * ((np.float64(x)',
     'result = float(-5.0 * ((np.float64(x)',
     "Gaussian constraint 10x too tight", "test_physics_inputs.py"),
    ("lab_band", "nslab/__init__.py",
     'terms = log_ndtr((f - lo) / w) + log_ndtr((hi - f) / w)',
     'terms = log_ndtr((lo - f) / w) + log_ndtr((f - hi) / w)',
     "band constraint inverted", "test_physics_inputs.py"),
    ("lab_hyper", "nslab/__init__.py",
     'cov += s * s * np.outer(m, m)',
     'pass',
     "correlated hypernuclear errors ignored", "test_physics_inputs.py"),
    ("lab_prex", "nslab/__init__.py",
     '"neutron skin 208Pb", 0.283, 0.071',
     '"neutron skin 208Pb", 0.183, 0.071',
     "PREX-II value altered", "test_physics_inputs.py"),
    ("ess", "nsinfer/__init__.py",
     'return float(w.sum() ** 2 / np.sum(w * w))',
     'return float(len(w))',
     "effective sample size ignores weights", "test_physics_inputs.py"),
    ("sobol", "nsinfer/__init__.py",
     'st[i] = 0.5 * np.mean(',
     'st[i] = 1.0 * np.mean(',
     "total Sobol index doubled", "test_physics_inputs.py"),
    ("two_gauss", "nsinfer/__init__.py",
     'z = cdf(m_max) - cdf(self.m_lo)',
     'z = 1.0',
     "mass-population truncation not normalized", "test_physics_inputs.py"),
    ("integ_ref", "nsinfer/__init__.py",
     '    if not (err <= max_integration_err):',
     '    if False:',
     "evidence accepted although it disagrees with the reference", "test_physics_inputs.py"),
    ("evidence_mean", "nsinfer/__init__.py",
     'lw_norm = logsumexp(lw[live])',
     'lw_norm = logsumexp(lw[live]) + 0.05',
     "evidence biased by 0.05 nat", "test_infer_v02.py"),
    ("nslang_mu", "nslang/ir.py",
     'return {s: sp.diff(e, n) for s, n in self.densities.items()}',
     "return {s: 2*sp.diff(e, n) if s == 'n' else sp.diff(e, n) for s, n in self.densities.items()}",
     "neutron chemical potential doubled", "test_physics_inputs.py"),
    ("nslang_press", "nslang/ir.py",
     'return sum(mu[s] * n for s, n in self.densities.items()) - self.expanded_energy()',
     'return sum(mu[s] * n for s, n in self.densities.items()) + self.expanded_energy()',
     "pressure sign", "test_physics_inputs.py"),
    ("love_factor", "nsstruct/__init__.py",
     '2 * k2 / (3 * c**5)',
     '2 * k2 / (3 * c**4)',
     "tidal deformability has the wrong power of compactness", "test_physics_structure.py"),
    ("frame_exterior", "nsstruct/__init__.py",
     'omega = w + 2 * j_ang / r**3',
     'omega = w - 2 * j_ang / r**3',
     "frame dragging outside the star has the wrong sign", "test_physics_structure.py"),
    ("failed_silent", "nsstruct/__init__.py",
     '    if out.failures:\n        warnings',
     '    if False:\n        warnings',
     "failed stars are dropped without a warning", "test_physics_structure.py"),
    ("branch_bridge", "nsstruct/__init__.py",
     'any(a.pc < pc < b.pc for pc in failed)',
     'False',
     "a stable branch is drawn across failed stars", "test_physics_structure.py"),
    ("scan_range", "nsstruct/branches.py",
     'if not pc_min < p_hi:',
     'if False:',
     "a reversed pressure range is accepted", "test_physics_structure.py"),
    ("radial_start", "nsstruct/radial.py",
     'lo = lowest_mode_bound(bg) if',
     'lo = -4e-3 if',
     "mode search starts above strongly unstable modes", "test_physics_structure.py"),
    ("radial_check", "nsstruct/radial.py",
     '        if v[0] < 0 and nodes[0] == 0:',
     '        if True:',
     "result is not checked to be the lowest mode", "test_physics_structure.py"),
    ("radial_metric", "nsstruct/radial.py",
     'om2 = s0 * (1 - 2 *',
     'om2 = -s0 * (1 - 2 *',
     "stable and unstable modes swapped", "test_physics_structure.py"),
    ("diag_copy", "nsstruct/diagnostics.py",
     'if name == "eos" or',
     'if False and',
     "a diagnostic EOS cannot be copied or sent to a worker process", "test_physics_inputs.py"),
    ("interp_enthalpy", "nseos/__init__.py",
     'return float((e + p) / (self.mu_t * np.exp(h - self.h_t)))',
     'return float((e + p) / self.mu_t)',
     "quark-phase density ignores the change of chemical potential", "test_physics_inputs.py"),
    ("missing_crust", "nseos/__init__.py",
     'CRUST_ROW_FM3 = 0.01',
     'CRUST_ROW_FM3 = 10.0',
     "a table without crust rows is accepted silently", "test_physics_inputs.py"),
    ("bag_sign", "nseos/__init__.py",
     'if not number or not np.isfinite(value) or value <= 0:',
     'if not number or not np.isfinite(value):',
     "negative bag constant accepted (it enters to the fourth power)", "test_physics_inputs.py"),
    ("population_empty", "nsinfer/__init__.py",
     '        if not m_max > self.m_lo:',
     '        if False:',
     "mass population with no allowed mass", "test_physics_inputs.py"),
    ("sbc_range", "nsinfer/__init__.py",
     'np.all((ranks >= 0) & (ranks <= n_post))',
     'True',
     "out-of-range calibration ranks are ignored", "test_physics_inputs.py"),
    ("sbc_stat", "nsinfer/__init__.py",
     'chi2_dist.sf(stat, n_bins - 1)',
     'chi2_dist.cdf(stat, n_bins - 1)',
     "calibration p-value inverted", "test_physics_inputs.py"),
    ("ess_negative", "nsinfer/__init__.py",
     ' or np.any(w < 0)',
     '',
     "negative weights accepted", "test_physics_inputs.py"),
    ("nslang_code", "nslang/ir.py",
     '        _check_arithmetic(ast.parse(src.strip(), mode="eval").body, local, where)',
     '        ast.parse(src.strip(), mode="eval")',
     "model text can reach Python attributes", "test_physics_inputs.py"),
    ("nslang_power", "nslang/ir.py",
     'abs(b) > 100',
     'abs(b) > 1e300',
     "a short expression can exhaust memory", "test_physics_inputs.py"),
]]


def mutate(m: Mutant, src: Path) -> str:
    """The text of the mutated file. ``old`` must be there; its first occurrence is replaced."""
    text = (src / m.file).read_text(encoding="utf-8")
    if m.old not in text:
        raise LookupError(f"{m.id}: the line it changes is no longer in {m.file}; update tests/mutants.py")
    return text.replace(m.old, m.new, 1)


def run(m: Mutant | None, tests: list[str]) -> tuple[int, str]:
    """pytest exit code and last lines for a temporary copy with ``m`` applied (None: unmodified)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for part in ("src", "tests", "models"):
            shutil.copytree(ROOT / part, Path(d, part), ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        shutil.copy(ROOT / "pyproject.toml", d)
        if m:
            Path(d, "src", m.file).write_text(mutate(m, ROOT / "src"), encoding="utf-8")
        env = dict(os.environ, PYTHONPATH=str(Path(d, "src")), PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1")
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "--tb=line", "-p", "no:cacheprovider",
                            *(f"tests/{t}" for t in tests)], cwd=d, env=env, capture_output=True, text=True)
        return r.returncode, "\n".join((r.stdout + r.stderr).strip().splitlines()[-4:])


def main(ids: list[str]) -> int:
    chosen = [m for m in MUTANTS if not ids or m.id in ids]
    unknown = set(ids) - {m.id for m in MUTANTS}
    if unknown:
        print("unknown ids:", sorted(unknown))
        return 2
    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
        controls = list(pool.map(lambda t: (t, *run(None, [t])), sorted({m.tests for m in chosen})))
        broken = [c for c in controls if c[1] != 0]
        if broken:
            print("the unmodified package already fails:", *broken, sep="\n")
            return 2
        results = list(pool.map(lambda m: (m, *run(m, [m.tests])), chosen))
    missed = 0
    for m, code, tail in results:
        caught = code == 1          # 1: a test failed. Any other code is an import, collection or usage error.
        missed += not caught
        print(f"{'caught' if caught else 'MISSED'}  {m.id:18s} {m.breaks}" + ("" if caught else f"\n{tail}"))
    print(f"{len(results) - missed} of {len(results)} deliberate errors caught")
    return int(missed > 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
