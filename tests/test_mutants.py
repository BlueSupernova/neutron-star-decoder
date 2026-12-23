"""The table of deliberate errors stays applicable. Running them is a separate, slower step: python tests/mutants.py"""
import ast
from pathlib import Path

import pytest
from mutants import MUTANTS, ROOT, mutate


@pytest.mark.parametrize("m", MUTANTS, ids=lambda m: m.id)
def test_deliberate_error_applies(m):
    text = mutate(m, ROOT / "src")
    assert text != (ROOT / "src" / m.file).read_text(encoding="utf-8")
    ast.parse(text)
    assert (Path(__file__).parent / m.tests).is_file()


def test_ids_are_unique():
    assert len({m.id for m in MUTANTS}) == len(MUTANTS)
