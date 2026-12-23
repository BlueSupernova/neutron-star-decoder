"""Physical constants (CODATA 2018 exact/recommended values; IAU 2015 nominal solar mass parameter) and conversions.

One place for every constant so streams stop re-declaring G (15 copies on main as of 2026-10-31).
"""
from __future__ import annotations

C_CGS = 2.99792458e10            # cm s^-1 (exact)
G_CGS = 6.67430e-8               # cm^3 g^-1 s^-2 (CODATA 2018)
GM_SUN_CGS = 1.3271244e26        # cm^3 s^-2 (IAU 2015 nominal)
M_SUN_G = GM_SUN_CGS / G_CGS     # g
HBARC_MEV_FM = 197.3269804       # MeV fm
HBAR_MEV_S = 6.582119569e-22     # MeV s
MEV_ERG = 1.602176634e-6         # erg (exact)
K_B_MEV = 8.617333262e-11        # MeV K^-1 (exact)
M_U_MEV = 931.49410242           # MeV
M_N_MEV = 939.56542052
M_P_MEV = 938.27208816
M_E_MEV = 0.51099895000
ALPHA_EM = 7.2973525693e-3
G_F_MEV2 = 1.1663787e-11         # MeV^-2 (Fermi constant / (hbar c)^3)
SIN_CABIBBO_PDG = 0.2250         # |V_us|-based value
SIN_CABIBBO_LEGACY = 0.231       # value used by Lattimer et al. 1991 and many cooling papers (declare which one you use)
N_SAT_FM3 = 0.16                 # reference saturation density used for scalings (declared convention)

GM_SUN_KM = GM_SUN_CGS / C_CGS**2 / 1e5                     # km
MEVFM3_TO_ERGCM3 = MEV_ERG * 1e39                          # 1 MeV fm^-3 in erg cm^-3
MEVFM3_TO_GCM3 = MEVFM3_TO_ERGCM3 / C_CGS**2               # mass-energy density
MEVFM3_TO_KM2 = G_CGS / C_CGS**4 * MEVFM3_TO_ERGCM3 * 1e10  # geometrized: km^-2
DYNCM2_TO_MEVFM3 = 1.0 / MEVFM3_TO_ERGCM3
GCM3_TO_MEVFM3 = 1.0 / MEVFM3_TO_GCM3
M_U_G = M_U_MEV * MEV_ERG / C_CGS**2


def mevfm3_to_km2(x: float) -> float:
    return x * MEVFM3_TO_KM2


def km2_to_mevfm3(x: float) -> float:
    return x / MEVFM3_TO_KM2


def msun_to_km(m: float) -> float:
    return m * GM_SUN_KM


def km_to_msun(m_km: float) -> float:
    return m_km / GM_SUN_KM


def kelvin_to_mev(t: float) -> float:
    return t * K_B_MEV

# Curated distribution API; generated without modifying kernels.
__all__ = ['C_CGS', 'G_CGS', 'GM_SUN_CGS', 'M_SUN_G', 'HBARC_MEV_FM', 'HBAR_MEV_S', 'MEV_ERG', 'K_B_MEV', 'M_U_MEV', 'M_N_MEV', 'M_P_MEV', 'M_E_MEV', 'ALPHA_EM', 'G_F_MEV2', 'SIN_CABIBBO_PDG', 'SIN_CABIBBO_LEGACY', 'N_SAT_FM3', 'GM_SUN_KM', 'MEVFM3_TO_ERGCM3', 'MEVFM3_TO_GCM3', 'MEVFM3_TO_KM2', 'DYNCM2_TO_MEVFM3', 'GCM3_TO_MEVFM3', 'M_U_G', 'mevfm3_to_km2', 'km2_to_mevfm3', 'msun_to_km', 'km_to_msun', 'kelvin_to_mev']
__api_stability__ = {'C_CGS': 'stable', 'G_CGS': 'stable', 'GM_SUN_CGS': 'stable', 'M_SUN_G': 'stable', 'HBARC_MEV_FM': 'stable', 'HBAR_MEV_S': 'stable', 'MEV_ERG': 'stable', 'K_B_MEV': 'stable', 'M_U_MEV': 'stable', 'M_N_MEV': 'stable', 'M_P_MEV': 'stable', 'M_E_MEV': 'stable', 'ALPHA_EM': 'stable', 'G_F_MEV2': 'stable', 'SIN_CABIBBO_PDG': 'stable', 'SIN_CABIBBO_LEGACY': 'stable', 'N_SAT_FM3': 'stable', 'GM_SUN_KM': 'stable', 'MEVFM3_TO_ERGCM3': 'stable', 'MEVFM3_TO_GCM3': 'stable', 'MEVFM3_TO_KM2': 'stable', 'DYNCM2_TO_MEVFM3': 'stable', 'GCM3_TO_MEVFM3': 'stable', 'M_U_G': 'stable', 'mevfm3_to_km2': 'stable', 'km2_to_mevfm3': 'stable', 'msun_to_km': 'stable', 'km_to_msun': 'stable', 'kelvin_to_mev': 'stable'}
