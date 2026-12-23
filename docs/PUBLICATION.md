# Making a release

The repository is https://github.com/BlueSupernova/neutron-star-decoder. Each release is
the owner's decision. Nothing is uploaded to PyPI.

1. Choose the version. Update it in `pyproject.toml`, `CITATION.cff`, `README.md`,
   `nsframework.__version__`, `manifest.json`, `PUBLIC_SNAPSHOT.json` (also `release_tag`) and
   the assertion in `tests/test_release.py`. Turn the "Unreleased" heading of `CHANGELOG.md`
   into that version, and write `RELEASE_NOTES_vX.Y.Z.md`.
2. Run `python -m pytest -q` and `python tests/mutants.py`. Record what was run, and what
   was not, in `VERIFICATION.md`.
3. Run `python scripts/release_files.py` with Python 3.12, last of all, and commit.
4. When CI is green on `main`, tag the commit (`git tag -a vX.Y.Z -m "Neutron Star Decoder X.Y.Z"`) and push the tag.
   For a version tag, CI also checks that the generated files match the source.
5. Attach the source archive and its SHA-256 checksum to the GitHub release.

Keep the AI-development disclosure, attribution, disclaimers and third-party notices.
Do not include datasets, papers, credentials or private research records.
