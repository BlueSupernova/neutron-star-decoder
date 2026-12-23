"""Language-neutral JSON table interchange, with explicit units and provenance."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import numpy as np


def validate(record: dict[str, Any]) -> None:
    """Validate schema and numeric thermodynamics screens; no physics certification."""
    try:
        import jsonschema
    except ModuleNotFoundError as exc:
        if exc.name != 'jsonschema':
            raise
        raise ImportError("JSON interchange requires jsonschema; install the 'test' or 'visualization' extra") from exc
    schema=json.loads((Path(__file__).parent/'assets'/'cold-table.schema.json').read_text(encoding='utf-8'))
    jsonschema.validate(record,schema)
    def finite_metadata(value):
        if isinstance(value, dict):
            for child in value.values():
                finite_metadata(child)
        elif isinstance(value, list):
            for child in value:
                finite_metadata(child)
        elif isinstance(value, str) and not value.strip():
            raise ValueError('provenance strings must contain non-whitespace text')
        elif isinstance(value, (float, int)) and not np.isfinite(value):
            raise ValueError('nonfinite JSON value')
    finite_metadata(record)
    tolerances=record['numerical_tolerances']
    if not all(np.isfinite(v) for v in tolerances.values()):
        raise ValueError('finite numerical tolerances required')
    columns=record['columns']; arrays=[np.asarray(columns[k],float) for k in ('mu_B','n_B','P','epsilon')]
    if len({len(a) for a in arrays})!=1:
        raise ValueError('columns must have equal lengths')
    mu,n,p,e=arrays
    if not np.isfinite(arrays).all() or np.any(mu<=0) or np.any(n<=0) or np.any(e<=0):
        raise ValueError('finite physical columns required')
    if any(np.any(np.diff(a)<=0) for a in arrays):
        raise ValueError('strictly monotone single-phase columns required; jumps need separate segments')
    try:
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            residual=np.max(np.abs((mu*n-e-p)/(e+p)))
            dp=np.gradient(p,mu,edge_order=2);dn=np.gradient(n,mu,edge_order=2)
            cs2=n/(mu*dn)
    except FloatingPointError as exc:
        raise ValueError('numerical overflow or singular derivative in thermodynamic screen') from exc
    if not np.isfinite(residual) or not all(np.isfinite(a).all() for a in (dp,dn,cs2)):
        raise ValueError('nonfinite numerical thermodynamic screen')
    if residual>record['numerical_tolerances']['first_law_relative'] or np.any(cs2<=0) or np.any(cs2>1):
        raise ValueError('thermodynamic identity or sampled causality screen failed')
    if np.max(np.abs(dp/n-1))>record['numerical_tolerances']['derivative_relative']:
        raise ValueError('pressure derivative inconsistent with density')


def read(path: str | Path) -> dict[str, Any]:
    """Read and validate versioned JSON; preserve metadata without promoting claims."""
    def reject_constant(value):
        raise ValueError(f'nonfinite JSON number {value} is not allowed')
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f'duplicate JSON key {key!r}')
            result[key] = value
        return result
    record=json.loads(Path(path).read_text(encoding="utf-8"),parse_constant=reject_constant,
                      object_pairs_hook=unique_object);validate(record);return record


def write(record: dict[str, Any], path: str | Path) -> None:
    """Validate before writing canonical JSON; nonfinite numbers are forbidden."""
    validate(record)
    Path(path).write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')

# Curated distribution API; generated without modifying kernels.
__all__ = ['read', 'write', 'validate']
__api_stability__ = {'read': 'experimental', 'write': 'experimental', 'validate': 'experimental'}
