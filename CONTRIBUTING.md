# Contributing

Bug reports, corrections, tests, documentation and new features are all welcome. You do
not need to be a physicist to help: unclear documentation and installation problems are
worth reporting too.

## Report a problem

[Open an issue](https://github.com/BlueSupernova/neutron-star-decoder/issues) and include:

- the package version, Python version and operating system;
- a short script that shows the problem, with the units of each input;
- what you expected and what you got, with the full error message if there is one;
- for a wrong number, the source of the right one: a paper, a closed form or another code.

**Security problems:** use "Report a vulnerability" on the repository's Security tab if it
is there. If it is not, open an issue that says only that you have found a security problem,
without details.

## Propose a change

For a new feature or a change in behavior, open an issue first so we can agree on the scope.
Small fixes can go straight to a pull request.

1. Fork the repository and create a branch.
2. Install it with the test tools: `python -m pip install -e '.[test]'`.
3. Make one change at a time, with a test and any documentation it needs.
4. Run the tests:

   ```sh
   python -m pytest -q
   python tests/mutants.py        # about a minute on four cores
   ```

5. Add a line under "Unreleased" at the top of [CHANGELOG.md](CHANGELOG.md). Add that heading
   if it is not there.
6. Open a pull request that says what changed, why, and how you checked it.

Run `python scripts/release_files.py` if you add, remove or rename a public name. It rebuilds
`API.md`, `api.json`, `manifest.json` and `PUBLIC_SNAPSHOT.json`; do not edit those by hand.

## Tests

A test of a formula needs an expected value from somewhere else: a closed form, a
published number with its source, or `tests/reference_solver.py`, which solves the
stellar equations with separate code. Do not paste the package's own output in as
the expected value.

`tests/mutants.py` lists deliberate errors, each breaking one formula, constant or
guard. The tests must fail for every one. When you add a formula or a guard, add an
entry; when you change a line that is listed, update its entry.

Do not loosen a tolerance or change a benchmark just to make a test pass. If a check fails
and you cannot fix it, say so in the pull request.

## Scientific changes

- Give units for every input and output, and the range where the method is valid.
- Cite the source of each equation, constant and data set.
- Refuse bad input with a clear error. Do not return a guess.
- Keep claims modest. A passing test shows that the code solves its equations, not that a
  model describes real neutron stars.
- Link to data sets instead of adding them, and list them in [docs/DATA.md](docs/DATA.md).

## AI assistance and licensing

AI-assisted contributions are fine. Say so in the pull request, and check the result
yourself before you send it.

Contributions are accepted under the project's [BSD-3-Clause license](LICENSE). Only send
work you have the right to share, and name any code or text you adapted, with its license.
