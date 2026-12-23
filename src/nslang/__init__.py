"""NSLang: a small typed modeling language for dense-matter models, embedded in Python (prototype v0.1).

Three layers, each usable alone:
  units      static dimension types over sympy expression trees (base dimensions energy and length);
  reactions  a reaction and conservation database with rank, relaxation-hierarchy and observability checks;
  ir         the model language: parse, type-check, derive chemical potentials, pressure and equilibrium.
The formal definitions are in historical research source
"""
from .ir import NSLangError, TypedModel, compile_model
from .reactions import Network, load
from .units import Dim, DimensionError, dim_of, parse_dim

__all__ = ["NSLangError", "TypedModel", "compile_model", "Network", "load", "Dim", "DimensionError", "dim_of",
           "parse_dim"]
__version__ = "0.1.0"

# Curated distribution API; generated without modifying kernels.
__all__ = ['NSLangError', 'TypedModel', 'compile_model', 'Network', 'load', 'Dim', 'DimensionError', 'dim_of', 'parse_dim']
__api_stability__ = {'NSLangError': 'experimental', 'TypedModel': 'experimental', 'compile_model': 'experimental', 'Network': 'experimental', 'load': 'experimental', 'Dim': 'experimental', 'DimensionError': 'experimental', 'dim_of': 'experimental', 'parse_dim': 'experimental'}
