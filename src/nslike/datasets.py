"""Registry of released NICER (M, R) posterior products, their sampling priors and observation groups.

Every entry records: where the samples come from (URL, archive member, column order, weights), the non-data
sampling prior to divide out, which observation group it belongs to (analyses of the same photons are
alternatives), what it already conditions on, the published summary used as a reproduction gate, and how
well the prior specification is verified.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .priors import FlatMR, UniformCompactnessUniformMass, UniformInverseCompactness


@dataclass(frozen=True)
class Dataset:
    id: str
    star: str
    analysis: str
    group: str
    source_url: str
    raw_name: str
    member: str | None  # path inside an archive, or None for a plain text file
    columns: tuple[str, ...]  # order among "M", "R", "w"
    prior: object
    prior_verified: str
    published_r: tuple[float, float, float]  # 16 / 50 / 84 % equatorial radius [km]
    published_m: tuple[float, float, float] | None
    conditions_on: tuple[str, ...] = field(default_factory=tuple)
    license: str = ""
    reference: str = ""
    # v0.2: every underlying measurement the product used (photon sets, radio timing, distances). Two factors of one
    # joint likelihood must not share any entry (combine.check_independent).
    uses: tuple[str, ...] = field(default_factory=tuple)


REGISTRY: dict[str, Dataset] = {d.id: d for d in [
    Dataset(
        id="J0030_Miller2019_3spot", star="PSR J0030+0451", analysis="Illinois–Maryland, three ovals",
        group="J0030_NICER_2017-2018", raw_name="J0030_3spot_RM.txt", member=None, columns=("R", "M"),
        source_url="https://zenodo.org/records/3473466/files/J0030_3spot_RM.txt?download=1",
        prior=UniformCompactnessUniformMass(0.125, 0.3125, 1.0, 2.4),
        prior_verified="ranges verified (Miller et al. 2019, arXiv:1912.05705, Table 1: GM/(c^2 R_e) 0.125-0.3125, M 1.0-2.4 Msun); uniform shape inferred, not printed in the table",
        published_r=(11.96, 13.02, 14.26), published_m=(1.30, 1.44, 1.59),
        license="CC-BY-4.0", reference="Miller et al. 2019, ApJL 887, L24; Zenodo 3473466",
        uses=("photons:NICER:J0030:2017-2018", "distance:J0030:parallax")),
    Dataset(
        id="J0740_Salmi2024", star="PSR J0740+6620", analysis="X-PSI, gamma NxX headline",
        group="J0740_NICER_XMM_2018-2022", raw_name="salmi_mr.tar.gz",
        member="mr_samples_and_contours/J0740_gamma_NxX_lp40k_se001_mrsamples_post_equal_weights.dat",
        columns=("M", "R"), source_url="https://zenodo.org/records/10519473/files/mr_samples_and_contours.tar.gz?download=1",
        prior=FlatMR(), prior_verified="verified (Salmi et al. 2024, arXiv:2406.14466, Table: R_eq ~ U(3 r_g(1), 16), (M, cos i) ~ N(mu, Sigma) radio prior kept as data)",
        published_r=(11.61, 12.49, 13.77), published_m=(2.004, 2.073, 2.142),
        conditions_on=("J0740_radio_Fonseca2021",), license="CC-BY-4.0",
        reference="Salmi et al. 2024, ApJ 974, 294; Zenodo 10519473",
        uses=("photons:NICER:J0740:2018-2022", "photons:XMM:J0740", "radio:J0740:mass-inclination:Fonseca2021",
              "distance:J0740")),
    Dataset(
        id="J0437_Choudhury2024", star="PSR J0437−4715", analysis="X-PSI CST+PDT headline (3C50, AGN background)",
        group="J0437_NICER_2017-2021", raw_name="choudhury_headline.tar.gz",
        member="headline_result_samples_and_contours/samples/J0437_3C50_BKG_AGN_hiMN_lowXPSI_mrsamples_post_equal_weights.dat",
        columns=("M", "R"), source_url="https://zenodo.org/records/13766753/files/headline_result_samples_and_contours.tar.gz?download=1",
        prior=FlatMR(), prior_verified="verified (Choudhury et al. 2024, arXiv:2407.06789, Sec. 2 and Table: flat R_eq density shaped by Riley 2021 Sec. 2.2.1 limits, R_eq ~ U(3 r_g(1), 16); M ~ N(1.418, 0.044) radio prior kept)",
        published_r=(10.73, 11.36, 12.31), published_m=(1.381, 1.418, 1.455),
        conditions_on=("J0437_radio_Reardon2024",), license="CC-BY-4.0",
        reference="Choudhury et al. 2024, ApJL 971, L20; Zenodo 13766753",
        uses=("photons:NICER:J0437:2017-2021", "radio:J0437:mass-inclination-distance:Reardon2024")),
    Dataset(
        id="J0614_Mauviard2025", star="PSR J0614−3329", analysis="X-PSI ST+PDT headline",
        group="J0614_NICER_XMM", raw_name="mauviard_mr.tar.gz",
        member="J0614_ST_PDT_20kLP_0p05SE_0p1ET_mrsamples_post_equal_weights.dat", columns=("M", "R"),
        source_url="https://zenodo.org/records/15603406/files/MR_samples_and_contours.tar.gz?download=1",
        prior=FlatMR(r_min=6.0), prior_verified="verified (Mauviard et al. 2025, arXiv:2506.14883, Table 4: R_eq ~ U(6, 16) km, M ~ N(1.44, 0.07) radio prior kept, R_polar/r_g > 3, 13.7 <= log g <= 15)",
        published_r=(9.43, 10.29, 11.30), published_m=(1.37, 1.44, 1.50),
        conditions_on=("J0614_radio_MeerKAT",), license="CC-BY-4.0",
        reference="Mauviard et al. 2025, ApJ (arXiv:2506.14883); Zenodo 15603406",
        uses=("photons:NICER:J0614", "photons:XMM:J0614", "radio:J0614:mass", "distance:J0614")),
    Dataset(
        id="J0614_Miller2026_NICERonly", star="PSR J0614−3329", analysis="Illinois–Maryland, three circles, NICER only",
        group="J0614_NICER_XMM", raw_name="J0614_NICER_rm.txt", member=None, columns=("R", "M", "w"),
        source_url="https://zenodo.org/records/22131748/files/J0614_NICER_rm.txt?download=1",
        prior=UniformInverseCompactness(3.2, 8.0),
        prior_verified="range verified (Miller et al. 2026, arXiv:2609.00965, Table 1: c^2 R_e/GM 3.2-8.0, M ~ N(1.44, 0.07)); uniform shape inferred (stated as uniform for J0740 in Riley 2021 footnote on Miller 2021)",
        published_r=(9.88, 11.16, 12.77), published_m=None,
        conditions_on=("J0614_radio_MeerKAT",), license="CC0-1.0",
        reference="Miller et al. 2026, arXiv:2609.00965; Zenodo 22131748",
        uses=("photons:NICER:J0614", "radio:J0614:mass")),
]}


@dataclass(frozen=True)
class Measurement:
    """A non-NICER factor that may enter a joint likelihood (radio mass, GW event), declared so the overlap guard can
    see it. ``uses`` lists the underlying measurements exactly as the NICER entries do."""
    id: str
    kind: str
    uses: tuple[str, ...]
    reference: str


MEASUREMENTS: dict[str, Measurement] = {m.id: m for m in [
    Measurement("J0740_radio_Fonseca2021", "radio mass", ("radio:J0740:mass-inclination:Fonseca2021",),
                "Fonseca et al. 2021, ApJL 915, L12 (already inside J0740_Salmi2024)"),
    Measurement("J0437_radio_Reardon2024", "radio mass", ("radio:J0437:mass-inclination-distance:Reardon2024",),
                "Reardon et al. 2024, ApJL 971, L18 (already inside J0437_Choudhury2024)"),
    Measurement("J0614_radio_MeerKAT", "radio mass", ("radio:J0614:mass",),
                "radio-timing mass N(1.44, 0.07) used by Mauviard 2025 and Miller 2026 (already inside both)"),
    Measurement("GW170817_GWTC1", "gravitational wave", ("strain:LIGO-Virgo:GW170817",),
                "Abbott et al. 2019, PRX 9, 031040; DCC P1800370-v5"),
    Measurement("GW170817_PRX2019_properties", "gravitational wave", ("strain:LIGO-Virgo:GW170817",),
                "Abbott et al. 2019, PRX 9, 011001 (same strain as GWTC-1; an alternative, never a second factor)"),
]}

# Curated distribution API; generated without modifying kernels.
__all__ = ['Dataset', 'Measurement', 'REGISTRY', 'MEASUREMENTS']
__api_stability__ = {'Dataset': 'experimental', 'Measurement': 'experimental', 'REGISTRY': 'experimental', 'MEASUREMENTS': 'experimental'}
