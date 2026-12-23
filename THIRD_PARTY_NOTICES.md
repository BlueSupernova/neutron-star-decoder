# Attribution and third-party notices

Substantial portions of this software were generated using AI coding systems under the direction of Eric Meier. The numerical methods and scientific claims should be evaluated using the documented tests, assumptions, limitations, and independent verification evidence.

**Human developer / project attribution: Eric Meier.** Substantial portions of the code were AI-generated under his direction. Intended BSD-3-Clause notice for copyrightable project contributions he has authority to license: `Copyright (c) 2026 Eric Meier`. This does not assert that wholly AI-generated expression is copyrightable or that third-party code belongs to the project.

This release contains project Python code, synthetic tests, a local digest helper and bibliographic/diagnostic metadata. No observational samples, EOS tables, papers, figures,
Julia/Lean code or vendored runtime dependencies are included. Substantial portions of the project's source code were **AI-generated under the sole human developer's direction**. This explicit disclosure is not an assertion that all generated output is copyrightable or that generated code came free of third-party rights. The human developer selects and integrates project results. License and provenance obligations for third-party source, assets and data remain separate; the project cannot grant rights it does not hold.

Scientific provenance (equations/coefficients are distinct from code rights):
Lindblom, ApJ 398, 569 (1992), enthalpy stellar structure;
Hinderer, ApJ 677, 1216 (2008), tidal response;
Hartle, ApJ 150, 1005 (1967), slow rotation;
Read et al., PRD 79, 124032 (2009), crust and polytrope coefficients;
Yagi and Yunes, Science 341, 365 (2013), I-Love fit;
Pereira et al., ApJ 860, 12 (2018), radial interface conditions;
Takatsy and Kovacs, PRD 102, 028501 (2020), tidal discontinuity correction.
Constants and CompOSE/Haensel reader conventions retain source docstrings.
A bounded 27-source review on 2026-11-21 found no identifiable vendored third-party code or conflicting source license; sources, scientific coefficients and cited literature are not treated as exclusive property of the project. This review is documented in the private source-bound license record and does not guarantee that generative AI output contains no similarity to pre-existing works.

Separately installed runtime dependencies: NumPy, SciPy and SymPy (BSD family),
mpmath (BSD family), PyYAML (MIT). These summaries do not replace the exact
installed LICENSE/NOTICE files, especially SciPy/NumPy BLAS and compiler runtime
notices. Dependencies are not vendored or relicensed. The Linux release candidate should preserve resolved binary dependency license inventories. macOS/Windows are not first-alpha supported platforms and need no first-alpha acceptance inventory.

Experimental module provenance: Gaussian KDE and log-density interpolation use
NumPy/SciPy primitives; statistical sources and assumptions remain in docstrings.
Evidence/importance diagnostics credit Vehtari, Gelman & Gabry; sensitivity estimators
credit Saltelli/Jansen; simulation-based calibration credits Talts et al. (2018).
Nested sampling uses separately installed dynesty (Speagle 2020, MNRAS 493, 3132,
https://doi.org/10.1093/mnras/staa278). Laboratory summaries credit PREX-II
(https://doi.org/10.1103/PhysRevLett.126.172502), CREX
(https://doi.org/10.1103/PhysRevLett.129.042501) and Gal et al. (2016,
https://doi.org/10.1103/RevModPhys.88.035004). Dataset citations, original URLs
and source-annotated licenses are in nslike.datasets and docs/DATA.md.
The synthetic depth model is project-generated diagnostic metadata, not an
observational dataset or a certified real-product error bound.

Optional dependencies jsonschema (MIT), h5py (BSD-3-Clause) and dynesty (MIT)
are separately installed, not vendored. CI uses GitHub's checkout/setup-python
actions by reference, not incorporated action source. Source and ZIP contain
no third-party binaries or runtime library source. Preserve the actual resolved
packages' LICENSE/NOTICE files when distributing environments or binary bundles;
such bundles are outside this release. No additional redistribution obligation
for unbundled dependencies is represented as satisfied by this notice alone.

NSLang uses SymPy, standard dimensional analysis and project-authored reaction
metadata. Reaction-channel provenance: Haensel, Potekhin & Yakovlev (2007),
Neutron Stars 1; Haensel, Levenfish & Yakovlev (2002), A&A 381, 1080;
Alford & Haber (2021), https://arxiv.org/abs/2009.05181 . Reaction lists
are bookkeeping, not rate calculations; primary-text re-verification is pending.
No source text or implementation from those publications is bundled.
