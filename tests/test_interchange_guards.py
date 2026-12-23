import builtins
import copy
import json

import numpy as np
import pytest

from nsframework.interchange import read, validate, write
from test_interchange import record


@pytest.mark.parametrize("key", ["first_law_relative", "derivative_relative"])
def test_nan_tolerance_cannot_disable_physics_screen(key):
    r = record()
    r['columns']['epsilon'] = (1.1 * np.array(r['columns']['epsilon'])).tolist()
    r['numerical_tolerances'][key] = float('nan')
    with pytest.raises(ValueError):
        validate(r)


def test_nonfinite_json_rejected_on_read(tmp_path):
    r = record()
    r['numerical_tolerances']['first_law_relative'] = float('nan')
    path = tmp_path / 'bad.json'
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError):
        read(path)


def test_missing_optional_validator_has_actionable_error(monkeypatch):
    original = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == 'jsonschema':
            raise ModuleNotFoundError("No module named 'jsonschema'", name='jsonschema')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', importing)
    with pytest.raises(ImportError, match='jsonschema.*test'):
        validate(record())


def test_units_and_overflow_fail_before_writing(tmp_path):
    r = record()
    r['units']['P'] = 'GeV^4'
    with pytest.raises(Exception, match='MeV fm'):
        write(r, tmp_path / 'bad.json')
    assert not (tmp_path / 'bad.json').exists()
    r = record()
    for key in r['columns']:
        r['columns'][key] = np.linspace(1e307, 1.5e307, 128).tolist()
    with pytest.raises(ValueError, match='numerical'):
        validate(r)
