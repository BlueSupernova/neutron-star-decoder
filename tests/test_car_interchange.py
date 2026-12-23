import copy
import json
import numpy as np
import pytest
from nsframework.interchange import validate, read
from test_interchange import record


def test_64_row_analytic_table_and_boundary_convergence():
    errors = []
    for rows in (32, 64, 128):
        r = record()
        mu = np.linspace(1000., 1200., rows); k = 1e-10
        r['columns'] = dict(mu_B=mu.tolist(), n_B=(4*k*mu**3).tolist(),
                            P=(k*mu**4).tolist(), epsilon=(3*k*mu**4).tolist())
        validate(r)
        errors.append(np.max(abs(np.gradient(k*mu**4, mu, edge_order=2)/(4*k*mu**3)-1)))
    assert errors[0]/errors[1] > 3.8 and errors[1]/errors[2] > 3.8


@pytest.mark.parametrize('text', ['"source": "a", "source": "b"',
                                  '"source": "a", "source": "a"'])
def test_duplicate_provenance_rejected(tmp_path, text):
    p = tmp_path/'dup.json'
    p.write_text(json.dumps(record()).replace('"source": "manufactured test"', text))
    with pytest.raises(ValueError, match='duplicate'):
        read(p)


@pytest.mark.parametrize('key', ['source', 'physical_order', 'verification_status', 'domain'])
def test_blank_provenance_rejected(key):
    r = record(); r[key] = '   '
    with pytest.raises(ValueError):
        validate(r)
