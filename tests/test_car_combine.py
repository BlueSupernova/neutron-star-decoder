from dataclasses import replace
import numpy as np
import pytest
from nslike.datasets import REGISTRY
from nslike.combine import check_independent, sample_fingerprint, DoubleCountingError


def test_relabelled_registry_product_rejected():
    original = REGISTRY['J0030_Miller2019_3spot']
    renamed = replace(original, id='copy', group='other', uses=('arbitrary photons',))
    with pytest.raises(DoubleCountingError):
        check_independent([original, renamed])
    with pytest.raises(DoubleCountingError, match='registry'):
        check_independent([renamed])


def test_content_identity_ignores_row_order():
    assert sample_fingerprint([1., 2.], [11., 12.]) == sample_fingerprint([2., 1.], [12., 11.])


def test_raw_and_standardized_content_overlap(monkeypatch, tmp_path):
    from nslike import fetch
    from nslike.combine import relation
    a, b = REGISTRY['J0030_Miller2019_3spot'], REGISTRY['J0740_Salmi2024']
    monkeypatch.setattr(fetch, 'cache_dir', lambda: tmp_path)
    monkeypatch.setattr(fetch, 'pinned_raw_sha256', lambda _: 'a'*64)
    assert relation(a, b) == 'shared-content'
    monkeypatch.setattr(fetch, 'pinned_raw_sha256', lambda name: name)
    monkeypatch.setattr(fetch, 'verify_standardized', lambda d: {})
    (tmp_path/'std').mkdir()
    for d in (a, b):
        np.savez(tmp_path/'std'/f'{d.id}.npz', M=[1., 2.], R=[11., 12.])
    assert relation(a, b) == 'shared-content'


def test_joint_checks_content_and_binds_verified_product(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from nslike import fetch
    from nslike.combine import JointLikelihood
    a, b = REGISTRY['J0030_Miller2019_3spot'], REGISTRY['J0740_Salmi2024']
    monkeypatch.setattr(fetch, 'cache_dir', lambda: tmp_path)
    monkeypatch.setattr(fetch, 'verify_standardized', lambda d: {})
    (tmp_path/'std').mkdir()
    np.savez(tmp_path/'std'/f'{a.id}.npz', M=[1., 2.], R=[11., 12.], w=[1., 2.])
    np.savez(tmp_path/'std'/f'{b.id}.npz', M=[1.1, 2.1], R=[11., 12.], w=[1., 1.])
    la = SimpleNamespace(name=a.id, m=np.array([1., 2.]), r=np.array([11., 12.]), weights=np.array([1., 2.]))
    lb = SimpleNamespace(name=b.id, m=la.m.copy(), r=la.r.copy(), weights=None)
    with pytest.raises(DoubleCountingError, match='sample content'):
        JointLikelihood([a, b], [la, lb])
    JointLikelihood([a], [la])  # control: matching verified samples and weights
    la.weights = np.ones(2)
    with pytest.raises(DoubleCountingError, match='samples do not match'):
        JointLikelihood([a], [la])
