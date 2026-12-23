# GitHub publication instructions

These are future owner-executed commands. Release preparation creates no public
repository, changes no existing repository visibility and performs no PyPI upload.
The version remains the previously prepared `0.1.0a0`, not a newly invented alpha.

Proposed repository: **neutron-star-decoder** under **BlueSupernova**.
Description: Python tools for neutron-star EOS and structure, with explicitly
experimental likelihood, inference and laboratory constraints.
Topics: `neutron-stars`, `equation-of-state`, `astrophysics`, `nuclear-physics`,
`scientific-computing`, `python`, `bayesian-inference`, `research-software`.

First create an empty public repository named neutron-star-decoder in the GitHub
UI, without a README, license or .gitignore. Review the supplied manifest and ZIP,
then run from the exported directory (which initially has no .git):

```sh
cd neutron-star-decoder
git init --initial-branch=main
git add .
git commit -m "Initial Neutron Star Decoder alpha 0.1.0a0"
git tag -a v0.1.0-alpha -m "Neutron Star Decoder 0.1.0a0"
git remote add origin https://github.com/BlueSupernova/neutron-star-decoder.git
git push -u origin main
git push origin v0.1.0-alpha
```

Review `git status` before committing: only the standalone payload belongs here.
The software was developed substantially using AI-assisted/AI-generated code;
keep its disclosure, attribution, disclaimers and third-party notices intact.
The planned research website is https://neutronstarsdecoded.com; do not describe
it as deployed until deployment is separately confirmed. Set a repository URL in
CITATION.cff and project metadata only after the public repository exists.

## Proposed initial release notes

Neutron Star Decoder 0.1.0a0 is the initial Python alpha from the Neutron Stars
Decoded research program. It includes conditional cold EOS, TOV structure,
static tides, slow-rotation inertia, profiles and branch searches, with explicit
API stability tiers. Likelihood reconstruction, inference diagnostics, laboratory
constraints, NSLang typed models/reaction bookkeeping, radial modes and JSON interchange are experimental.

BSD-3-Clause; copyright Eric Meier. Development used substantial AI assistance
and generated code. Synthetic examples and bounded numerical regressions are
provided. No calibrated core-composition inference, general KDE accuracy
certificate, complete branch/spectral guarantee, or near-critical radial precision
claim is made. The known stable radial discrepancy (0.156886 vs 0.180 kHz) remains.
No datasets, papers, private research records or Git history are included.
Linux x86-64/CPython 3.11–3.13 is the initial target; current executed evidence and
skipped checks are distinguished in VERIFICATION.md. Julia/Lean, Windows/macOS
and clean-install verification were not run for this final packaging task.

Attach the prepared source ZIP and its checksum/manifest to the initial GitHub
release after checking their hashes. There is no PyPI publication step.

## Subsequent releases from the research source

1. Review the incremental scientific/source diff from the last export. Preserve
   explicit allowlists, source-rights review, API tiers and accepted limitations.
   Do not recursively copy the private repository or its history.
2. In the private packaging configuration update the version in allowlist.json,
   public pyproject/CITATION/README/changelog and version assertions; review any
   source hash changes and rights records. Keep the distribution/import ownership.
3. Run the documented exporter to a new directory, scientific and packaging tests,
   build and manifest/archive checks. Document skipped checks separately. Keep
   exact source snapshot, payload manifest, artifact hashes and private audit.
4. Use a separate public checkout. Copy only the manifest-listed payload plus
   manifest.json into it, remove obsolete formerly exported files explicitly,
   and preserve that checkout's .git. Never copy private audit/clearance/history.
5. Review its Git diff, update release notes, commit, create the next version tag
   and push that public branch/tag. Each public release is separately authorized.

The maintained source repository documents the exact reproducible
export command; the public distribution contains everything needed to use/build
it without access to that source. The manifest hashes all payload files except
itself; ZIP checksums are external to avoid circular self-hashing.
