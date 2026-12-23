"""Installed metadata and explicit caller-owned scientific table directories."""
import os
from pathlib import Path

def metadata(name: str) -> Path:
    """Return bundled metadata; never observed samples."""
    return Path(__file__).parent / "assets" / name

def tables() -> Path:
    """Require NS_TOOLKIT_DATA; no search of a private or installed checkout."""
    if "NS_TOOLKIT_DATA" not in os.environ or not os.environ["NS_TOOLKIT_DATA"].strip():
        raise FileNotFoundError("Scientific tables are not distributed. Set NS_TOOLKIT_DATA to an authorized external data directory.")
    path = Path(os.environ["NS_TOOLKIT_DATA"]).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"NS_TOOLKIT_DATA is not a directory: {path}")
    return path

# Curated distribution API; generated without modifying kernels.
__all__ = ['tables']
__api_stability__ = {'tables': 'provisional'}
