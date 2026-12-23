"""Positive-supported 2D likelihood attack using the actual MRLikelihood evaluator."""
from pathlib import Path
import argparse,sys,json
import numpy as np

def main(source,out,n=20000):
    from nslike.certify import certify
    from nslike.mr import MRLikelihood
    from nslike.eos_marginal import Branch,MassPopulation,log_marginal
    class Flat:
        def logpdf(self,m,r):return np.zeros(np.broadcast(m,r).shape)
        def log_density_formula(self,m,r):return self.logpdf(m,r)
    rng=np.random.default_rng(60931);s=.001;A=.999
    raw=rng.normal(size=n*2);x=raw[rng.random(len(raw))>A*np.exp(-raw*raw/(2*s*s))][:n]
    m=rng.normal(1.5,.15,n);r=12+.8*x
    mm=np.linspace(1.35,1.65,301);b0=Branch(mm,np.full_like(mm,12.));b1=Branch(mm,np.full_like(mm,12.8));pop=MassPopulation(m_lo=1.35,dm=.002)
    def ev(idx,bw):
        lk=MRLikelihood('notch',m[idx],r[idx],None,Flat(),bw_scale=bw)
        return {'notch_logratio':float(log_marginal([b0],lk,pop)-log_marginal([b1],lk,pop))}
    c=certify(ev,n,budget=.1,n_boot=20,seed=31,support_ok={'notch_logratio':True})['notch_logratio']
    exact=.5+np.log1p(-A)
    ans=c.as_dict()|{'truth':float(exact),'actual_error':float(abs(exact-c.value)),
        'density_positive_everywhere':True,'seed':60931,'n_samples':n,'support_note':'Both entire line segments lie inside positive support; broad density samples surround each. This is a narrow dip, not a missing island.'}
    out.write_text(json.dumps(ans,indent=2)+'\n');print(json.dumps(ans,indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--n',type=int,default=20000);a=p.parse_args();main(a.source,a.out,a.n)
