"""Standalone synthetic core regressions and export-boundary checks."""
import importlib
import json
from pathlib import Path
import numpy as np
import pytest
from nseos import SelfBound, TabulatedEOS, hybrid_css
from nsstruct import solve_star
from nsunits import mevfm3_to_km2, km2_to_mevfm3
from nsframework.resources import tables

ROOT = Path(__file__).resolve().parents[1]


def test_catalog_exports_resolve():
    catalog = json.loads((ROOT/'api.json').read_text(encoding='utf-8'))
    for symbol in catalog['symbols']:
        module, name = symbol.rsplit('.', 1)
        imported = importlib.import_module(module)
        assert name in imported.__all__ and hasattr(imported, name), symbol
    assert importlib.import_module('nsframework').__version__ == '0.1.0a1'


def test_frozen_conditional_star_and_refinement():
    a = solve_star(SelfBound(145.), 100.)
    b = solve_star(SelfBound(145.), 100., rtol=1e-10)
    assert a.mass == pytest.approx(1.75396545223476, rel=1e-8)
    assert a.radius == pytest.approx(11.381495856495398, rel=1e-8)
    assert a.love_lambda == pytest.approx(115.87496280752666, rel=1e-7)
    for field in ('mass', 'radius', 'love_lambda', 'inertia'):
        assert getattr(a, field) == pytest.approx(getattr(b, field), rel=1e-6)
    assert not a.physical_validated


def test_synthetic_table_and_maxwell():
    n = np.geomspace(.001, 1., 100); p = 100*n*n
    base = TabulatedEOS(n, p, 939*n+p)
    for eos, pc in ((base, 10.), (hybrid_css(base, .3, .2, 1/3), 30.)):
        star = solve_star(eos, pc)
        assert np.isfinite([star.mass, star.radius, star.love_lambda]).all()
        assert min(star.mass, star.radius, star.love_lambda) > 0
    assert km2_to_mevfm3(mevfm3_to_km2(100.)) == pytest.approx(100., rel=1e-14)


def test_only_explicit_external_table_directory(monkeypatch, tmp_path):
    monkeypatch.delenv('NS_TOOLKIT_DATA', raising=False)
    with pytest.raises(FileNotFoundError, match='NS_TOOLKIT_DATA'):
        tables()
    for value in ('', str(tmp_path/'absent')):
        monkeypatch.setenv('NS_TOOLKIT_DATA', value)
        with pytest.raises(FileNotFoundError):
            tables()
    monkeypatch.setenv('NS_TOOLKIT_DATA', str(tmp_path))
    assert tables() == tmp_path


def test_catalog_lists_exactly_the_public_names():
    # Hashes and full API text are checked for version tags only: python scripts/release_files.py --check
    catalog = json.loads((ROOT/'api.json').read_text(encoding='utf-8'))['symbols']
    modules = {'.'.join(f.relative_to(ROOT/'src').with_suffix('').parts).removesuffix('.__init__')
               for f in (ROOT/'src').rglob('*.py')}
    public = {f'{m}.{name}': tier for m in modules
              for name, tier in getattr(importlib.import_module(m), '__api_stability__', {}).items()}
    assert public == {s: d['tier'] for s, d in catalog.items()}, 'run python scripts/release_files.py'
    for f in ROOT.joinpath('src').rglob('*.py'):
        assert ('/'+'workspace'+'/') not in f.read_text(encoding='utf-8')


def test_gw_integrity_gate_does_not_need_optional_parser(monkeypatch, tmp_path):
    import builtins
    from nslike.gw import load_gwtc1, open_gwtc1_verified
    real_import = builtins.__import__
    def without_h5py(name, *args, **kwargs):
        if name == 'h5py':
            raise AssertionError('parser imported before source integrity gate')
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', without_h5py)
    path = tmp_path/'corrupt.hdf5'; path.write_bytes(b'not the pinned release')
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        load_gwtc1(str(path))
    with pytest.raises(ValueError, match='SHA256 mismatch'):
        with open_gwtc1_verified(str(path)):
            pass
