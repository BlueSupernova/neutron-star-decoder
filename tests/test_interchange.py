import copy
import numpy as np
import pytest
from nsframework.interchange import read, write, validate

def record():
    mu=np.linspace(1000.,1200.,128);k=1e-10
    return dict(schema_version='1.0',classification='synthetic',physical_order='analytic test gas',
        assumptions=['P=k mu^4; hbar=c=1 after unit conversion'],source='manufactured test',
        verification_status='analytic identity only',uncertainty={'numerical':'finite difference grid','physical':'synthetic'},
        units={'mu_B':'MeV','n_B':'fm^-3','P':'MeV fm^-3','epsilon':'MeV fm^-3'},domain='1000<=mu<=1200 MeV',
        columns={'mu_B':mu.tolist(),'n_B':(4*k*mu**3).tolist(),'P':(k*mu**4).tolist(),'epsilon':(3*k*mu**4).tolist()},
        numerical_tolerances={'first_law_relative':1e-10,'derivative_relative':.01})

def test_roundtrip_and_invalid_physics(tmp_path):
    r=record();out=tmp_path/'table.json';write(r,out);assert read(out)==r
    for key in ('n_B','epsilon','mu_B'):
        broken=copy.deepcopy(r);broken['columns'][key][30]=float('nan')
        with pytest.raises(ValueError):validate(broken)
    broken=copy.deepcopy(r);broken['columns']['epsilon'][30]*=1.1
    with pytest.raises(ValueError):validate(broken)
    broken=copy.deepcopy(r);broken['columns']['P'].pop()
    with pytest.raises(ValueError):validate(broken)
