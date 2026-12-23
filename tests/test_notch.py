"""The withdrawn heuristic can be stable while missing a positive-support notch."""
import json
from pathlib import Path
import pytest
from notch_fixture import main


@pytest.mark.slow
def test_positive_support_notch_remains_uncertified(tmp_path):
    output = tmp_path/'notch.json'
    main(Path('.'), output, n=40000)
    result = json.loads(output.read_text())
    assert result['density_positive_everywhere'] and result['support_ok']
    assert result['half_width'] == pytest.approx(.080047673, abs=2e-6)
    assert result['actual_error'] == pytest.approx(6.884431808, abs=2e-6)
    assert result['empirical_stable'] and result['converged']
    assert not result['accepted'] and result['certification'] == 'uncertified'
