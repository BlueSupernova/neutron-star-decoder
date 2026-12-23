"""A second stellar solver, used only to check the package. It shares no code or constants with it.

Radius is the independent variable (the package uses enthalpy) and the equations are written out separately:
TOV; Hinderer's y = r H'/H; Hartle's frame dragging. A first-order transition is handled by stopping at its pressure.
"""
import numpy as np
from scipy.constants import physical_constants
from scipy.integrate import solve_ivp

G, C, GM_SUN = physical_constants["Newtonian constant of gravitation"][0], 299792458.0, 1.3271244e20   # SI; IAU 2015
K = 1.602176634e-13 * 1e45 * G / C**4 * 1e6      # MeV fm^-3 -> km^-2
MSUN_KM = GM_SUN / C**2 / 1e3


def star(phases, pc, transitions=(), rtol=1e-10):
    """phases[i](P) -> (eps, d eps/dP) in MeV fm^-3 from the center outward; transitions[i] is the pressure between
    phases i and i + 1. Returns mass [Msun], radius [km], tidal deformability and moment of inertia [g cm^2]."""
    ec = phases[0](pc)[0] * K
    p0, r0 = pc * K, 1e-4
    state = [p0 - 2 * np.pi * r0**2 * (ec + p0) * (ec / 3 + p0), 4 * np.pi / 3 * ec * r0**3, 2.0, 1.0,
             16 * np.pi / 5 * (ec + p0) * r0]
    ends = list(transitions) + [pc * 1e-13]
    for i, (phase, p_end) in enumerate(zip(phases, ends)):
        def rhs(r, s):
            p, m, y, w, dw = s
            e, dedp = phase(max(p, p_end * K) / K)
            e *= K
            lam = 1 / (1 - 2 * m / r)
            dnu = 2 * (m + 4 * np.pi * r**3 * p) * lam / r**2
            q = 4 * np.pi * lam * (5 * e + 9 * p + (e + p) * dedp) - 6 * lam / r**2 - dnu**2
            dy = -(y * y + y * lam * (1 + 4 * np.pi * r * r * (p - e)) + r * r * q) / r
            dj = -4 * np.pi * r * (e + p) * lam
            return [-(e + p) * dnu / 2, 4 * np.pi * r * r * e, dy, dw, -(4 / r + dj) * dw - 4 / r * dj * w]

        def surface(r, s):
            return s[0] - p_end * K
        surface.terminal = True
        sol = solve_ivp(rhs, (r0, 100.0), state, method="LSODA", rtol=rtol, atol=[1e-18, 1e-14, 1e-10, 1e-12, 1e-14],
                        events=surface)
        r0, state = sol.t[-1], sol.y[:, -1].copy()
        inner, outer = phase(p_end)[0], phases[i + 1](p_end)[0] if i + 1 < len(phases) else 0.0
        state[2] -= 4 * np.pi * r0**3 * (inner - outer) * K / (state[1] + 4 * np.pi * r0**3 * p_end * K)
    _, m, y, w, dw = state
    c = m / r0
    k2 = 8 * c**5 / 5 * (1 - 2 * c) ** 2 * (2 + 2 * c * (y - 1) - y) / (
        2 * c * (6 - 3 * y + 3 * c * (5 * y - 8)) + 4 * c**3 * (13 - 11 * y + c * (3 * y - 2) + 2 * c * c * (1 + y))
        + 3 * (1 - 2 * c) ** 2 * (2 - y + 2 * c * (y - 1)) * np.log(1 - 2 * c))
    j = r0**4 * dw / 6
    inertia = j / (w + 2 * j / r0**3) * 1e9 * C**2 / G * 1e7      # km^3 -> g cm^2
    return dict(mass=m / MSUN_KM, radius=r0, love_lambda=2 * k2 / 3 / c**5, inertia=inertia)
