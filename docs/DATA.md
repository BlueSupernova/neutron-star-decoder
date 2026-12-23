# External data and provenance

No datasets, EOS tables, source papers or observational samples are redistributed.
The bundled registries contain citations, source URLs, identities and checksums;
a citation or hash is not a grant of redistribution rights. Independently check
the source's current terms, version and required acknowledgment before retrieval.

For a registered NICER posterior, inspect `nslike.datasets.REGISTRY` and fetch only
the required product, into `$NSLIKE_CACHE` (default `~/.cache/nslike`):

```sh
python -m nslike.fetch J0030_Miller2019_3spot
```

This performs an explicit network download and checks pinned hashes. It can be
large; review the source URL and expected byte count in
`src/nsframework/assets/MANIFEST.json` first. Standardized samples have sidecars
binding column order, raw/derived hashes, weights and transformation version.
`--record` is an internal registry-maintenance option, not a public retrieval step;
do not modify installed pins to accept changed data. Registry licenses are source
annotations (CC-BY-4.0 or CC0-1.0), not fresh legal verification of current records.
Attribute each product's authors and Zenodo record when using it.

GW170817 tooling reads a caller-acquired GWTC-1 HDF5 release from LIGO DCC
https://dcc.ligo.org/LIGO-P1800370/public (v5). Install the `observations` extra,
review the release terms, and pass the explicit file path to `nslike.gw.load_gwtc1`.
No GW download happens on import. Prior/support/depth limitations remain experimental.

For EOS tables use https://compose.obspm.fr/ or another authorized original source.
Pass your explicit path to a reader, verify units and checksum, and preserve its
source license. `NS_TOOLKIT_DATA` may name an authorized external table directory;
there is no private-checkout fallback. Missing files raise rather than inventing
an EOS or composition. Registry references to SLy4/BSk metadata do not bundle those tables.

For hypernuclear data, consult Gal, Hungerford & Millener (2016), Rev. Mod. Phys.
88, 035004, https://doi.org/10.1103/RevModPhys.88.035004 .
`load_hypernuclear(path)` expects comma-separated, headerless rows (comment lines
start with #); columns 0/1/6/7/8/9 are label/A/reaction/l/binding energy/error,
with energies/errors in MeV. A published source is not automatically redistributable.
Supply a properly sourced table and explicit class-offset uncertainties; none is
shipped. PREX-II/CREX scalar summaries retain their original citations in nslab.
