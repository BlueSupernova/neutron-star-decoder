# Neutron Star Decoder 0.1.0a1

This alpha fixes wrong results and a security problem in 0.1.0a0. **If you have an earlier copy, please update.**

## Fixed

- **Security:** NSLang model text could run Python code. Expressions are now limited to arithmetic on declared names.
- **Wrong results:** for strongly unstable stars, `fundamental_mode` could return the first overtone and so report the
  star as stable. It now finds the lowest mode and checks that it did.
- `sequence` now reports stars that could not be solved, and `stable_branches` no longer joins branches across them.
- Invalid inputs that used to be accepted now raise an error, such as a negative bag constant or a reversed pressure range.
- `DiagnosticEOS` objects can be copied and pickled.
- The package builds in CI.

## Added

- A warning when an equation-of-state table has no crust.
- Tests against a separate solver, exact formulas and published values: 332 in all, up from 148.
- A list of 66 deliberate errors that the tests must catch.
- CI on Linux, Windows and macOS, and contribution guidelines.

[CHANGELOG.md](https://github.com/BlueSupernova/neutron-star-decoder/blob/v0.1.0a1/CHANGELOG.md) has the full list.

## Install

Python 3.11–3.13. The package is not on PyPI. Download the `.whl` file below, then:

```sh
python -m pip install neutron_star_decoder-0.1.0a1-py3-none-any.whl
```

`SHA256SUMS.txt` has the checksums.

## Limits

This is research software, developed with substantial AI assistance. It does not establish what is inside any real
neutron star. The likelihood, inference, laboratory, NSLang and radial-mode tools are experimental, and radial
frequencies very close to the maximum mass remain imprecise. See
[SCIENCE.md](https://github.com/BlueSupernova/neutron-star-decoder/blob/v0.1.0a1/SCIENCE.md) and
[VERIFICATION.md](https://github.com/BlueSupernova/neutron-star-decoder/blob/v0.1.0a1/VERIFICATION.md).
