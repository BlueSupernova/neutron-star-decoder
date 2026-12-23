"""Cold, barotropic EOS representations in the pseudo-enthalpy variable h = int dP/(eps + P).

Every EOS exposes: p(h), eps(h), deps/dp(h) on smooth segments; explicit first-order jumps (h, P, Delta eps);
surface energy density (nonzero for self-bound matter); h_of_p; n_of_h (baryon density, when defined).
Units: MeV fm^-3 for P and eps, fm^-3 for n.

Classes: TabulatedEOS (any monotone table), piecewise_polytrope (Read et al. 2009 with SLy crust),
hybrid_css (Maxwell jump + constant sound speed), SelfBound, Incompressible.
Also: consistency_report (first law, monotonicity, causality, stability) and read_compose_cold (CompOSE 1D).
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import PchipInterpolator

from nsunits import GCM3_TO_MEVFM3, DYNCM2_TO_MEVFM3, M_U_G, C_CGS

GCC_TO_MEVFM3 = GCM3_TO_MEVFM3


class AcausalEOSError(ValueError):
    """A requested state lies where the EOS has c_s^2 > 1 (superluminal); v0.3 post-audit F11."""


class UnavailableMicrophysicsError(NotImplementedError):
    """A quantity the model does not define was requested (e.g. composition of an agnostic quark phase)."""


class MissingCrustWarning(UserWarning):
    """A table starts above crust densities, so its outer layers come from a generic extension, not from the table."""


CRUST_ROW_FM3 = 0.01   # a table whose first row is above this has no inner-crust rows (crust-core transition ~0.08)


def _positive(name: str, value) -> float:
    number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not number or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}")
    return float(value)


class EOS:
    """Interface. Subclasses implement _eval(h) -> (p, eps, deps_dp) on h in [0, h_max].

    v0.3 attributes: ``registry_id`` / ``registry_base`` (set only when the model identity is established, e.g. by
    file hash or by ``registered_eos``), ``p_causal_max`` (largest pressure up to which c_s^2 <= 1; structure solvers
    refuse central pressures above it). ``acausal_benchmark`` is legacy descriptive metadata and does not authorize
    a bypass. Structure accepts the exact Incompressible class or an explicit DiagnosticEOS wrapper, recording the
    diagnostic reason on the result. Neither establishes physical validity.
    """
    jumps: list[tuple[float, float, float]]
    surface_eps: float
    h_max: float
    p_max: float
    label: str
    registry_id: str | None = None
    registry_base: str | None = None
    acausal_benchmark: bool = False

    @property
    def p_causal_max(self) -> float:
        return self.p_max

    def eval(self, h: float) -> tuple[float, float, float]:
        return self._eval(min(max(h, 0.0), self.h_max))

    def h_of_p(self, p: float) -> float:
        raise NotImplementedError

    def n_of_h(self, h: float) -> float:
        raise NotImplementedError


@dataclass
class TabulatedEOS(EOS):
    """Monotone table (n, P, eps); h integrated on a refined PCHIP interpolant (coarse-node quadrature violates
    dP/dh = eps + P at the 0.3% level — a documented failure). Below the first row a Gamma = 4/3 extension
    matched in P and eps continues to P = 0. If the first row is above ``CRUST_ROW_FM3`` that extension replaces the
    whole crust and can add kilometers to the radius, so a MissingCrustWarning is issued."""
    n: np.ndarray
    p: np.ndarray
    e: np.ndarray
    label: str = "tabulated"
    refine: int = 40
    jumps: list = field(default_factory=list)
    surface_eps: float = 0.0
    h_start: float | None = None   # v0.2: for an upper phase segment, the enthalpy at its first row (no extension)

    def __post_init__(self) -> None:
        n, p, e = (np.asarray(a, float) for a in (self.n, self.p, self.e))
        _validate_cold_columns(n, p, e)
        if np.any(np.diff(p) <= 0):
            raise ValueError("single-phase pressure must strictly increase; use from_table for Maxwell plateaus")
        if isinstance(self.refine, bool) or not isinstance(self.refine, (int, np.integer)) or self.refine < 2:
            raise ValueError("refine must be an integer >= 2")
        if self.h_start is not None and (not np.isfinite(self.h_start) or self.h_start < 0):
            raise ValueError("h_start must be finite and non-negative")
        self.dropped_rows = 0  # retained diagnostic: rows are never silently removed
        le_of_lp = PchipInterpolator(np.log(p), np.log(e))
        ln_of_lp = PchipInterpolator(np.log(p), np.log(n))
        lp = np.linspace(np.log(p[0]), np.log(p[-1]), self.refine * len(p))
        pf, ef, nf = np.exp(lp), np.exp(le_of_lp(lp)), np.exp(ln_of_lp(lp))
        # Gamma = 4/3 extension below the table, closed form: eps = a P^(3/4) + 3P gives h = ln(1 + 4 P^(1/4)/a)
        p0, e0 = pf[0], ef[0]
        a = (e0 - 3 * p0) / p0**0.75
        if self.h_start is not None:
            a, h0 = max(a, 1e-30), float(self.h_start)
        elif a <= 0:
            raise ValueError("lowest table row is too stiff for a Gamma=4/3 extension")
        else:
            h0 = float(np.log1p(4 * p0**0.25 / a))
            if n[0] > CRUST_ROW_FM3:
                warnings.warn(f"{self.label}: the first row is at n = {n[0]:.3g} fm^-3, so the crust is a generic "
                              "Gamma = 4/3 extension; radii and tidal deformabilities depend on it. Join a crust table "
                              "to remove this.", MissingCrustWarning, stacklevel=3)
        h = h0 + cumulative_trapezoid(pf / (ef + pf), lp, initial=0.0)
        self._h, self._p, self._e, self._n = h, pf, ef, nf
        self._dedp = np.gradient(ef, pf)
        # v0.3: causality limit of the table (first refined row with deps/dP < 1, i.e. c_s^2 > 1)
        bad = self._dedp < 1.0 - 1e-9
        self._p_causal = float(pf[np.argmax(bad) - 1]) if bad.any() and np.argmax(bad) > 0 else (
            float(pf[0]) if bad.any() else float(pf[-1]))
        self.n_first_acausal = float(nf[np.argmax(bad)]) if bad.any() else None
        self._a, self._p0, self._h0, self._n0 = a, p0, h0, nf[0]
        self._mu_ref = (e0 + p0) / (nf[0] * np.exp(h0))  # first law below the table: n = (eps+P)/(mu_ref e^h)
        self.h_max, self.p_max = float(h[-1]), float(pf[-1])

    @property
    def p_causal_max(self) -> float:
        return self._p_causal

    def _eval(self, h: float) -> tuple[float, float, float]:
        if h >= self._h0:
            return (float(np.interp(h, self._h, self._p)), float(np.interp(h, self._h, self._e)),
                    float(np.interp(h, self._h, self._dedp)))
        if h <= 0:
            return 0.0, 0.0, 0.0  # (eps+P) deps/dP -> 0 at the surface
        p = (self._a * np.expm1(h) / 4) ** 4
        return float(p), float(self._a * p**0.75 + 3 * p), float(0.75 * self._a * p**-0.25 + 3)

    def h_of_p(self, p: float) -> float:
        if p >= self._p0:
            return float(np.interp(np.log(p), np.log(self._p), self._h))
        return float(np.log1p(4 * p**0.25 / self._a))

    def h_of_n(self, n: float) -> float:
        return float(np.interp(np.log(n), np.log(self._n), self._h))

    def n_of_h(self, h: float) -> float:
        if h >= self._h0:
            return float(np.exp(np.interp(h, self._h, np.log(self._n))))
        p, e, _ = self._eval(h)
        return float((e + p) / (self._mu_ref * np.exp(h))) if p > 0 else 0.0

    @classmethod
    def from_haensel_table(cls, path: str | Path, label: str = "SLy4 (Douchin & Haensel 2001)") -> "TabulatedEOS":
        """Columns: index, n_B [fm^-3], rho [g cm^-3] (total mass-energy density), P [dyn cm^-2].

        v0.3: ``registry_id`` is set only if the file's SHA256 matches a registered model's provenance hash."""
        rows = [ln.split() for ln in Path(path).read_text(encoding="utf-8").splitlines() if ln.strip() and ln.split()[0].isdigit()]
        a = np.array([[float(r[1]), float(r[2]), float(r[3])] for r in rows])
        a = a[np.argsort(a[:, 0])]
        out = cls(a[:, 0], a[:, 2] * DYNCM2_TO_MEVFM3, a[:, 1] * GCC_TO_MEVFM3, label=label)
        from .registry import file_identity
        out.registry_id = file_identity(path)
        return out


class PhaseChain(EOS):
    """Several tabulated phases joined by Maxwell jumps at constant pressure (v0.2).

    Built by ``from_table`` when a table contains plateaus (consecutive rows at equal P with increasing eps). The
    pseudo-enthalpy is continuous across a Maxwell jump (dh = dP/(eps + P) and P is constant), so each jump sits at
    one h; the lower phase is used for h <= h_jump. v0.1 dropped the plateau rows and interpolated straight across
    the jump, turning a first-order transition into a steep smooth segment.
    """

    def __init__(self, segments: list, label: str = "phase chain"):
        self.segments = segments
        self.bounds = [seg.h_max for seg in segments[:-1]]
        self.jumps = []
        for lo, hi in zip(segments[:-1], segments[1:]):
            p_lo, e_lo, _ = lo.eval(lo.h_max)
            self.jumps.append((lo.h_max, p_lo, float(hi._e[0] - e_lo)))
        self.surface_eps = segments[0].surface_eps
        self.h_max, self.p_max, self.label = segments[-1].h_max, segments[-1].p_max, label

    @property
    def p_causal_max(self) -> float:
        for seg in self.segments:
            if seg.p_causal_max < seg.p_max:
                return seg.p_causal_max
        return self.p_max

    def _seg(self, h: float):
        k = int(np.searchsorted(self.bounds, h, side="left"))
        return self.segments[min(k, len(self.segments) - 1)]

    def _eval(self, h: float):
        return self._seg(h)._eval(h)

    def h_of_p(self, p: float) -> float:
        for seg in self.segments:
            if p <= seg.p_max:
                return seg.h_of_p(p)
        return self.segments[-1].h_of_p(p)

    def n_of_h(self, h: float) -> float:
        return self._seg(h).n_of_h(h)

    def h_of_n(self, n: float) -> float:
        for seg in self.segments:
            if n <= seg._n[-1]:
                return seg.h_of_n(max(n, seg._n[0]))
        return self.segments[-1].h_of_n(n)


def _validate_cold_columns(n, p, e):
    if any(a.ndim != 1 for a in (n, p, e)) or not (len(n) == len(p) == len(e)) or len(n) < 2:
        raise ValueError("cold columns must be one-dimensional, equal length and contain >=2 rows")
    if any(not np.isfinite(a).all() or np.any(a <= 0) for a in (n, p, e)):
        raise ValueError("cold columns must be finite and positive in fm^-3 and MeV fm^-3")
    if np.any(np.diff(n) <= 0) or np.any(np.diff(e) <= 0) or np.any(np.diff(p) < 0):
        raise ValueError("cold table requires increasing n/epsilon and nondecreasing P; rows are not discarded")


def from_table(n, p, e, label: str = "tabulated", plateau_rtol: float = 1e-6, min_jump: float = 1e-4):
    """Build an EOS from a cold table, keeping Maxwell plateaus as explicit jumps (PhaseChain) instead of dropping
    them. A plateau is a run of rows with |dP/P| < plateau_rtol whose eps rises by more than min_jump (relative)."""
    n, p, e = (np.asarray(a, float) for a in (n, p, e))
    _validate_cold_columns(n, p, e)
    if not np.isfinite([plateau_rtol, min_jump]).all() or plateau_rtol <= 0 or min_jump < 0:
        raise ValueError("finite plateau_rtol>0 and min_jump>=0 required")
    flat = np.abs(np.diff(p)) / p[1:] < plateau_rtol
    cuts, i = [], 0
    while i < len(flat):
        if flat[i]:
            j = i
            while j + 1 < len(flat) and flat[j + 1]:
                j += 1
            if (e[j + 1] - e[i]) / e[i] > min_jump:
                cuts.append((i, j + 1))   # rows i..j+1 are the coexistence region
            i = j + 1
        else:
            i += 1
    if not cuts:
        return TabulatedEOS(n, p, e, label=label)
    segs, start, h_next = [], 0, None
    for lo, hi in cuts:
        seg = TabulatedEOS(n[start:lo + 1], p[start:lo + 1], e[start:lo + 1], label=label, h_start=h_next)
        segs.append(seg)
        h_next, start = seg.h_max, hi
    segs.append(TabulatedEOS(n[start:], p[start:], e[start:], label=label, h_start=h_next))
    return PhaseChain(segs, label=label)


@dataclass
class _CSS(EOS):
    """Analytic constant-sound-speed segment: eps + P = A + k P, k = 1 + 1/cs2."""
    a: float
    cs2: float
    p_t: float
    h_t: float
    p_cap: float = 4000.0
    label: str = "css"
    jumps: list = field(default_factory=list)
    surface_eps: float = 0.0

    mu_t: float | None = None   # baryon chemical potential at h_t (MeV); enables n_of_h via mu = mu_t e^(h - h_t)

    def __post_init__(self) -> None:
        if not (np.isfinite(self.cs2) and 0 < self.cs2 <= 1.0):
            raise AcausalEOSError(f"constant sound speed requires 0 < cs2 <= 1, got {self.cs2} (post-audit F11)")
        if not (np.isfinite(self.p_cap) and self.p_cap > self.p_t):
            raise ValueError(f"p_cap = {self.p_cap} must be finite and above the transition pressure {self.p_t}")
        self.k = 1 + 1 / self.cs2
        self.h_max = self.h_t + np.log((self.a + self.k * self.p_cap) / (self.a + self.k * self.p_t)) / self.k
        self.p_max = self.p_cap

    def _eval(self, h: float) -> tuple[float, float, float]:
        p = ((self.a + self.k * self.p_t) * np.exp(self.k * (h - self.h_t)) - self.a) / self.k
        return float(p), float(self.a + self.k * p - p), 1.0 / self.cs2

    def h_of_p(self, p: float) -> float:
        return self.h_t + float(np.log((self.a + self.k * p) / (self.a + self.k * self.p_t)) / self.k)

    def n_of_h(self, h: float) -> float:
        """Baryon density from the cold first law: mu = (eps + P)/n and dh = d ln mu, so mu = mu_t e^(h - h_t).
        Requires mu_t (continuity of mu and P at a Maxwell transition fixes it); otherwise undefined."""
        if self.mu_t is None:
            raise UnavailableMicrophysicsError("baryon density of this CSS segment needs mu_t (no base model given)")
        p, e, _ = self._eval(h)
        return float((e + p) / (self.mu_t * np.exp(h - self.h_t)))

    def mu_of_h(self, h: float) -> float:
        if self.mu_t is None:
            raise UnavailableMicrophysicsError("chemical potential undefined without mu_t")
        return float(self.mu_t * np.exp(h - self.h_t))


def SelfBound(b14_mev: float, cs2: float = 1 / 3, p_cap: float = 4000.0) -> EOS:
    """Self-bound matter eps = 4B + P/cs2 (bag-like); surface energy density 4B."""
    from nsunits import HBARC_MEV_FM
    b14_mev = _positive("b14_mev (B^(1/4) in MeV)", b14_mev)
    e0 = 4 * b14_mev**4 / HBARC_MEV_FM**3
    s = _CSS(a=e0, cs2=cs2, p_t=0.0, h_t=0.0, p_cap=p_cap, label=f"self-bound B^1/4={b14_mev} MeV")
    s.surface_eps = e0
    s.registry_id = "SelfBound_bag"
    return s


@dataclass
class Incompressible(EOS):
    """Uniform energy density e0: P(h) = e0 (e^h - 1). Analytic benchmark (Schwarzschild interior)."""
    e0: float
    p_cap: float = 1e5
    label: str = "incompressible"
    jumps: list = field(default_factory=list)

    acausal_benchmark: bool = True   # c_s = infinity: an analytic benchmark only, never a physical EOS

    def __post_init__(self) -> None:
        self.e0, self.p_cap = _positive("e0", self.e0), _positive("p_cap", self.p_cap)
        self.surface_eps = self.e0
        self.h_max = float(np.log(1 + self.p_cap / self.e0))
        self.p_max = self.p_cap

    def _eval(self, h: float) -> tuple[float, float, float]:
        return float(self.e0 * np.expm1(h)), self.e0, 0.0

    def h_of_p(self, p: float) -> float:
        return float(np.log1p(p / self.e0))


@dataclass
class Composite(EOS):
    """Low-density EOS up to h_t, then a jump and a high-density segment (hybrid stars)."""
    low: EOS
    high: EOS
    h_t: float
    p_t: float
    delta_e: float
    label: str = "composite"

    def __post_init__(self) -> None:
        self.jumps = list(self.low.jumps) + [(self.h_t, self.p_t, self.delta_e)]
        self.surface_eps = self.low.surface_eps
        self.h_max, self.p_max = self.high.h_max, self.high.p_max

    def _eval(self, h: float) -> tuple[float, float, float]:
        return self.low.eval(h) if h <= self.h_t else self.high.eval(h)

    def h_of_p(self, p: float) -> float:
        return self.low.h_of_p(p) if p <= self.p_t else self.high.h_of_p(p)

    def n_of_h(self, h: float) -> float:
        """v0.2 returned NaN above the jump (no n_B for the quark phase). v0.3 uses the high segment's first-law
        n_B when it is defined (CSS with mu_t from Maxwell continuity), else raises UnavailableMicrophysicsError."""
        if h <= self.h_t:
            return self.low.n_of_h(h)
        return self.high.n_of_h(h)

    @property
    def p_causal_max(self) -> float:
        low_c = self.low.p_causal_max
        return low_c if low_c < self.p_t * (1 - 1e-12) else self.high.p_causal_max

    def composition(self, h: float):
        if h > self.h_t:
            raise UnavailableMicrophysicsError("the agnostic CSS phase has no species composition (no rates)")
        raise UnavailableMicrophysicsError("composition must come from the registered base model's functional")


def hybrid_css(low: TabulatedEOS, n_t: float, jump: float, cs2: float, p_cap: float = 4000.0) -> Composite:
    """Maxwell transition at baryon density n_t (fm^-3) with jump Delta eps = jump * eps_t, then constant cs2.

    v0.3 (post-audit F11): 0 < cs2 <= 1 enforced; the transition must lie where the base is causal; mu and P are
    continuous at the Maxwell point, so mu_t = (eps_t + P_t)/n_t fixes n_B and mu in the CSS phase; the result carries
    registry_id 'CSS_hybrid' and registry_base = the base's registry identity (None if the base is unregistered)."""
    if not (np.isfinite(cs2) and 0 < cs2 <= 1.0):
        raise AcausalEOSError(f"hybrid_css requires 0 < cs2 <= 1, got {cs2}")
    if not (np.isfinite(jump) and jump >= 0):
        raise ValueError(f"jump must be >= 0, got {jump}")
    # v0.4 (final-audit F04): the onset must be a finite positive density inside the base's usable interval, and the
    # base must reproduce it. v0.3 interpolated h_of_n with clamping, so n_t = 1e-20 was silently built at the first
    # table row (n = 2.72e-14 fm^-3), n_t = 5 at the table end, and n_t < 0 produced NaNs.
    if not (isinstance(n_t, (int, float, np.integer, np.floating)) and np.isfinite(n_t) and n_t > 0):
        raise ValueError(f"transition density n_t must be a finite number > 0 fm^-3, got {n_t!r}")
    n_tab = getattr(low, "_n", None)
    if n_tab is not None and not (float(n_tab[0]) <= n_t <= float(n_tab[-1])):
        raise ValueError(f"n_t = {n_t} fm^-3 is outside the base table [{float(n_tab[0]):.4g}, "
                         f"{float(n_tab[-1]):.4g}] fm^-3; the onset is not clamped to another density")
    rid = getattr(low, "registry_id", None)
    if rid is not None:
        from .registry import load, ProhibitedCombination
        lim = load()["models"].get(rid, {}).get("validity", {}).get("n_max_fm3")
        if lim is not None and n_t > float(lim):
            raise ProhibitedCombination(f"R7: n_t = {n_t} fm^-3 above the validity of base {rid} (n_B <= {lim})")
    h_t = low.h_of_n(n_t)
    n_back = low.n_of_h(h_t)
    if not (np.isfinite(h_t) and np.isfinite(n_back) and abs(n_back / n_t - 1) <= 1e-6):
        raise ValueError(f"base does not reproduce the requested onset: n_t = {n_t}, n(h(n_t)) = {n_back}")
    p_t, e_t, _ = low.eval(h_t)
    if p_t > low.p_causal_max * (1 + 1e-9):
        raise AcausalEOSError(f"transition pressure {p_t:.4g} MeV fm^-3 is above the base's causal limit "
                              f"{low.p_causal_max:.4g}")
    e_plus = e_t * (1 + jump)
    mu_t = (e_t + p_t) / n_t
    high = _CSS(a=e_plus - p_t / cs2, cs2=cs2, p_t=p_t, h_t=h_t, p_cap=p_cap, mu_t=mu_t)
    out = Composite(low, high, h_t, p_t, e_plus - e_t, label=f"{low.label}+CSS(n_t={n_t}, j={jump}, cs2={cs2})")
    out.registry_id, out.registry_base = "CSS_hybrid", getattr(low, "registry_id", None)
    out.n_t = n_t
    return out


# Read et al. 2009 (PRD 79, 124032) Table II SLy crust fit: (K in p/c^2 = K rho^Gamma [cgs], Gamma, upper rho)
READ_CRUST = [(6.80110e-9, 1.58425, 2.44034e7), (1.06186e-6, 1.28733, 3.78358e11),
              (5.32697e1, 0.62223, 2.62780e12), (3.99874e-8, 1.35692, None)]


def piecewise_polytrope(logp1: float, g1: float, g2: float, g3: float, n_points: int = 1600,
                        *, acausal_benchmark: bool = False) -> TabulatedEOS:
    """Read et al. 2009 piecewise polytrope with the SLy crust; exact first-law table.

    Default returns the *causal portion only*, and a missing turning-point
    M_max must not be interpreted as a physical maximum. The explicit
    acausal_benchmark opt-in retains the published untruncated high-density
    extrapolation for comparisons with the historical Read Table III fit.
    Such a reference is not an admissible physical EOS for inference.
    """
    rho1, rho2 = 10**14.7, 10**15.0
    p1 = 10**logp1 / C_CGS**2
    k1, k2 = p1 / rho1**g1, p1 / rho1**g2
    k3 = k2 * rho2 ** (g2 - g3)
    kc, gc = READ_CRUST[3][0], READ_CRUST[3][1]
    rho_cc = (kc / k1) ** (1.0 / (g1 - gc))
    if not (READ_CRUST[2][2] < rho_cc < rho1):
        raise ValueError("crust-core junction outside crust piece 4")
    spec = [(READ_CRUST[0][0], READ_CRUST[0][1], 0.0), (READ_CRUST[1][0], READ_CRUST[1][1], READ_CRUST[0][2]),
            (READ_CRUST[2][0], READ_CRUST[2][1], READ_CRUST[1][2]), (kc, gc, READ_CRUST[2][2]),
            (k1, g1, rho_cc), (k2, g2, rho1), (k3, g3, rho2)]
    pieces, a = [], 0.0
    for i, (k, g, rlo) in enumerate(spec):
        if i:
            kp, gp, _, ap = pieces[-1]
            a = ((1 + ap) * rlo + kp * rlo**gp / (gp - 1)) / rlo - 1 - k * rlo ** (g - 1) / (g - 1)
        pieces.append((k, g, rlo, a))
    rho = np.geomspace(1e4, 1e16, n_points)
    p, e = np.empty_like(rho), np.empty_like(rho)
    for i, r in enumerate(rho):
        k, g, _, a = [pc for pc in pieces if pc[2] <= r][-1]
        p[i], e[i] = k * r**g, (1 + a) * r + k * r**g / (g - 1)
    cs2 = np.gradient(p, rho) / np.gradient(e, rho)
    ok = cs2 <= 1.0
    last = len(rho) if acausal_benchmark else (int(np.argmin(ok)) if not ok.all() else len(rho))
    out = TabulatedEOS(rho[:last] / M_U_G * 1e-39, p[:last] * GCC_TO_MEVFM3, e[:last] * GCC_TO_MEVFM3,
                       label=f"PP(logp1={logp1}, G={g1},{g2},{g3})"
                             + (" [UNPHYSICAL historical benchmark]" if acausal_benchmark else ""))
    out.acausal_benchmark = bool(acausal_benchmark)
    out.registry_id = None if acausal_benchmark else "PP_Read2009"
    if acausal_benchmark:
        from nsstruct.diagnostics import DiagnosticEOS
        return DiagnosticEOS(out, "explicit historical Read2009 untruncated acausal polytrope diagnostic")
    return out


# v0.4 (F04): positional parameter counts and keyword options each builder actually uses; anything else is rejected.
_BUILDERS = {"SLy4_DH2001": (0, 0, ()), "PP_Read2009": (4, 4, ("n_points",)), "CSS_hybrid": (3, 3, ("p_cap",)),
             "SelfBound_bag": (1, 1, ("cs2", "p_cap"))}


def registered_eos(model_id: str, *params, use: str = "structure", base: str | None = None, crust: str | None = None,
                   composition_from: str | None = None, temperature_mev: float = 0.0, n_max_fm3: float | None = None,
                   **kw) -> EOS:
    """Build a registered model after enforcing its registry entry (v0.3 public entry point).

    SLy4_DH2001 -> the shipped table (identity checked by SHA256); PP_Read2009 -> piecewise_polytrope(*params);
    CSS_hybrid -> hybrid_css(registered base, *params) with ``base`` required; SelfBound_bag -> SelfBound(*params).
    Blocked models (BSk core structure, SFHo hot, ...) raise ProhibitedCombination with the registry reason.

    v0.4 (2026-11-01, final-audit F04, Codex PR #78): v0.3 forwarded unknown keywords into ``**kw`` and ignored them,
    so T = 50 MeV, n_max = 100 fm^-3, a BSk24 crust and BSk24 composition on SLy4 all built a cold SLy4 table that the
    direct checker rejects. Now ``crust``, ``composition_from``, ``temperature_mev`` and ``n_max_fm3`` are passed to
    ``check_combination`` before anything is built (no waivers through the factory: use the checker explicitly to
    document a waiver), and the request is recorded on the result as ``registry_request``. Unknown keywords and wrong
    positional counts raise TypeError. Models without a builder (e.g. SLy4_CompOSE) still fail closed."""
    from .registry import ProhibitedCombination, check_combination, model
    from nsframework.resources import tables
    check_combination(model_id, crust=crust, composition_from=composition_from, temperature_mev=temperature_mev,
                      use=use, base=base, n_max_fm3=n_max_fm3)
    if model_id not in _BUILDERS:
        raise ProhibitedCombination(f"{model_id} has no builder in the shared toolkit")
    n_min, n_max_args, opts = _BUILDERS[model_id]
    if not (n_min <= len(params) <= n_max_args):
        raise TypeError(f"registered_eos({model_id!r}) takes {n_min}" + (f"-{n_max_args}" if n_max_args != n_min else "")
                        + f" positional parameter(s), got {len(params)}")
    unknown = sorted(set(kw) - set(opts))
    if unknown:
        raise TypeError(f"registered_eos({model_id!r}) does not use option(s) {unknown}; allowed {list(opts)}")
    if model_id == "SLy4_DH2001":
        e = TabulatedEOS.from_haensel_table(tables() / Path(model("SLy4_DH2001")["provenance"]["file"]).name)
        if e.registry_id != "SLy4_DH2001":
            raise ProhibitedCombination("toolkit/data/sly4.dat does not match the registered SHA256")
    elif model_id == "PP_Read2009":
        e = piecewise_polytrope(*params, **kw)
    elif model_id == "CSS_hybrid":
        e = hybrid_css(registered_eos(base, use="structure"), *params, **kw)
    else:
        e = SelfBound(*params, **kw)
    e.registry_request = dict(model=model_id, use=use, base=base, crust=crust, composition_from=composition_from,
                              temperature_mev=temperature_mev, n_max_fm3=n_max_fm3)
    return e


def consistency_report(n: np.ndarray, p: np.ndarray, e: np.ndarray, first_law_tol: float = 1e-3,
                       local_tol: float = 1e-2, n_max: float | None = None,
                       exclude: tuple[tuple[float, float, str], ...] = ()) -> dict:
    """Checks a cold table: monotonic P, eps, n; first law eps + P = n deps/dn; causality; stability dP/dn > 0.

    v0.1 passed a table on the *median* first-law residual alone, so a few badly inconsistent rows could hide behind
    a good median (audit finding, 2026-10-31). v0.2 also reports local statistics and requires them for ``passes``:
    * ``first_law_p99_abs`` and ``frac_over_local_tol`` over interior rows away from declared Maxwell plateaus;
    * plateau rows (|dP/P| < 1e-6 between rows with a finite eps jump) are reported in ``plateaus`` and excluded from
      the residual (there the finite-difference mu is not defined), never silently smoothed;
    * ``n_max``: causality and stability are judged only up to this density (e.g. n_c of the maximum-mass star);
      ``n_first_acausal`` is always reported.
    * ``exclude``: (n_lo, n_hi, reason) ranges left out of the first-law statistics (e.g. crust species boundaries);
      every exclusion is echoed in the report with its reason, so it cannot be silent.
    ``passes`` = monotonic and median < first_law_tol and p99 < local_tol and no acausal/unstable rows below n_max.
    """
    n, p, e = (np.asarray(a, float) for a in (n, p, e))
    dp_rel = np.diff(p) / np.maximum(p[1:], 1e-300)
    plateau = np.zeros(len(n), bool)
    pl_idx = np.nonzero((np.abs(dp_rel) < 1e-6) & (np.diff(e) / e[1:] > 1e-4))[0]
    plateau[pl_idx] = plateau[pl_idx + 1] = True
    mu = np.gradient(e, n)
    fl = (e + p - mu * n) / e
    near = plateau | np.r_[plateau[1:], False] | np.r_[False, plateau[:-1]]
    interior = np.ones(len(n), bool)
    interior[[0, -1]] = False
    use = interior & ~near
    for lo_, hi_, _why in exclude:
        use &= ~((n >= lo_) & (n <= hi_))
    cs2 = np.gradient(p, e)
    lim = np.ones(len(n), bool) if n_max is None else n <= n_max
    afl = np.abs(fl[use]) if use.any() else np.array([np.inf])
    report = dict(
        monotonic_n=bool(np.all(np.diff(n) > 0)), monotonic_p=bool(np.all(np.diff(p) >= 0)),
        monotonic_e=bool(np.all(np.diff(e) > 0)),
        first_law_max_abs=float(np.max(afl)), first_law_median_abs=float(np.median(afl)),
        first_law_p99_abs=float(np.percentile(afl, 99)), frac_over_local_tol=float(np.mean(afl > local_tol)),
        worst_row_n=float(n[use][np.argmax(afl)]) if use.any() else None,
        cs2_max=float(np.max(cs2[lim & ~near])), n_acausal=int(np.sum((cs2 > 1) & lim & ~near)),
        n_unstable=int(np.sum((np.gradient(p, n) <= 0) & lim & ~plateau)),
        n_first_acausal=float(n[np.argmax(cs2 > 1)]) if np.any(cs2 > 1) else None,
        plateaus=[dict(n_lo=float(n[i]), n_hi=float(n[i + 1]), p=float(p[i]), delta_eps=float(e[i + 1] - e[i]))
                  for i in pl_idx],
        excluded=[dict(n_lo=a, n_hi=b, reason=c) for a, b, c in exclude])
    report["passes"] = (report["monotonic_n"] and report["monotonic_p"] and report["monotonic_e"]
                        and report["first_law_median_abs"] < first_law_tol and report["first_law_p99_abs"] < local_tol
                        and report["n_acausal"] == 0 and report["n_unstable"] == 0)
    return report


def read_compose_cold(nb_path: str | Path, thermo_path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimal CompOSE reader for a cold, beta-equilibrated (one T, one Y_q) table.

    eos.nb: line 1 = first and last index, then one n_B per line [fm^-3].
    eos.thermo: line 1 = m_n m_p [MeV] lepton-flag; rows = i_T i_nb i_Yq p/n_B s/n_B mu_b/m_n-1 mu_q/m_n mu_l/m_n
    f/(n_B m_n)-1 e/(n_B m_n)-1 [N_add ...]. Returns (n [fm^-3], P [MeV fm^-3], eps [MeV fm^-3]).
    A table with several temperatures or charge fractions, repeated densities or an index outside eos.nb is refused:
    select one cold slice first.
    """
    nb_lines = Path(nb_path).read_text(encoding="utf-8").split()
    nb = np.array([float(x) for x in nb_lines[2:]])
    lines = Path(thermo_path).read_text(encoding="utf-8").splitlines()
    m_n = float(lines[0].split()[0])
    rows = np.array([[float(x) for x in ln.split()[:10]] for ln in lines[1:] if ln.strip()])
    for col, what in ((0, "temperature"), (2, "charge-fraction")):
        if len(np.unique(rows[:, col])) != 1:
            raise ValueError(f"table has {len(np.unique(rows[:, col]))} {what} indices; one cold slice is required")
    idx = rows[:, 1].astype(int) - int(nb_lines[0])
    if idx.min() < 0 or idx.max() >= len(nb) or len(np.unique(idx)) != len(idx):
        raise ValueError("density indices in eos.thermo must be unique and lie inside eos.nb")
    n = nb[idx]
    p = rows[:, 3] * n
    e = (rows[:, 9] + 1.0) * n * m_n
    order = np.argsort(n)
    return n[order], p[order], e[order]

# Curated distribution API; generated without modifying kernels.
__all__ = ['AcausalEOSError', 'UnavailableMicrophysicsError', 'MissingCrustWarning', 'EOS', 'TabulatedEOS', 'PhaseChain', 'from_table', 'SelfBound', 'Incompressible', 'Composite', 'hybrid_css', 'piecewise_polytrope', 'consistency_report', 'read_compose_cold']
__api_stability__ = {'AcausalEOSError': 'provisional', 'UnavailableMicrophysicsError': 'provisional', 'MissingCrustWarning': 'provisional', 'EOS': 'provisional', 'TabulatedEOS': 'provisional', 'PhaseChain': 'provisional', 'from_table': 'provisional', 'SelfBound': 'provisional', 'Incompressible': 'experimental', 'Composite': 'provisional', 'hybrid_css': 'provisional', 'piecewise_polytrope': 'provisional', 'consistency_report': 'provisional', 'read_compose_cold': 'provisional'}
