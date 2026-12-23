"""Trusted synthetic model; dimensions and conservation are not physical admission."""
from pathlib import Path
from nslang import compile_model
model = compile_model((Path(__file__).resolve().parents[1]/'models/npemu_demo.nsl').read_text())
print('Model:', model.name)
print('Chemical-potential species:', ', '.join(model.chemical_potentials()))
print('Reaction hierarchy:', model.network.hierarchy())
