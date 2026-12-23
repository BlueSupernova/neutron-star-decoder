"""Local file digest; no download or dataset registry API."""
import hashlib
from pathlib import Path

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for block in iter(lambda: fh.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

# Curated distribution API; generated without modifying kernels.
__all__ = ['sha256']
__api_stability__ = {'sha256': 'stable'}
