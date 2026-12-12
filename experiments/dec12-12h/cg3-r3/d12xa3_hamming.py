"""Post hoc action comparison on frozen CG3 distributions, no fit or selection."""
import argparse,json,math
from pathlib import Path
from collections import defaultdict
from fractions import Fraction
import numpy as np
import d12xa3_cgscore as S
M=S.M;D=S.D;G=S.G;H=S.H
assert H(Path(S.__file__))=='4f6cb1c903241920636ca2ff5492fc033483cac3ee6909836efcc9a8785e9b7f'

def repair(mu,ok,n,m):
    q=mu.argmax(2);B,E=q.shape
    available=np.ones(q.shape,dtype=bool)
    base=mu.max(2)
    for r in reversed(range(n,n+m-1)):
        gain=np.where(ok[:,:,r]&available,mu[:,:,r]-base,-np.inf)
        assert np.isfinite(gain.max(1)).all()
        p=gain.argmax(1);q[np.arange(B),p]=r
        available[np.arange(B),p]=False
    return q

def toy():
    # Four arrays for 1+2=3,3*3=9,9+3=12. Sites 2,3,5 choose x2 or R0.
    x=[1,2,3];s=[(1,0,2,3),(3,2,3,9),(9,0,3,12)]
    before=[(0,),(1,),(2,3),(2,3),(4,),(2,3)]
    ok=np.array([[[j in opts for j in range(5)]for opts in before]])
    examples=[]
    for r,v in ((1,9),(2,3)):
        z=np.zeros(ok.shape);z[:,:,[2,3]]=np.log([v,r])
        ln,p=D.infer(z,ok,3)
        ratio=Fraction(r*(v+r)**2,(v+r)**3-v**3)
        assert max(abs(p[0,i,3]-float(ratio))for i in (2,3,5))<1e-14
        q=p.argmax(2);g=D.decode(z,ok,3)[1];h=D.decode(p,ok,3)[1]
        assert int((g==3).sum())==1
        assert (q==3).sum()==(0 if r==1 else 3) and (h==3).sum()==(1 if r==1 else 3)
        examples.append(dict(weights=[r,v],marginal=str(ratio),independent=q.tolist(),map=g.tolist(),hamming=h.tolist()))
    return dict(x=x,steps=s,examples=examples)

def audit(held,archive):
    assert H(archive)==S.NPZ
    out={};equality=0;changes=0
    with np.load(archive,allow_pickle=False)as preds:
        for seed,groups in M.load(held,'held').items():
            for ti,teacher in enumerate(G.TEACHERS):
                buf=defaultdict(list)
                for f,y in groups:
                    n,m=f.n,f.m
                    z=f.logits(np.array(G.BETAS,dtype=float))
                    if ti:z+=2*f.X[:,:,:,0]*f.X[:,:,:,2]
                    true_ln,p=D.infer(z*math.log(2),f.ok,n);_,top=D.decode(z,f.ok,n)
                    oracle=D.decode(p,f.ok,n)[1]
                    bound=S.at(p,oracle).mean(axis=1)
                    for arm in (*G.ARMS,'oracle'):
                        k=f's{seed}_{teacher}_{arm}_{n}_{m}_'
                        if arm=='oracle':mu=p;g=top;u=p.argmax(2)
                        else:mu=preds[k+'mu'];g=preds[k+'map'];u=preds[k+'role']
                        greedy=repair(mu,f.ok,n,m)
                        h=D.decode(mu,f.ok,n)[1]
                        value=S.at(mu,h).mean(axis=1)
                        invalid=~S.connected(u,n,m)
                        assert (np.abs(value[~invalid]-mu.max(2).mean(1)[~invalid])<1e-11).all()
                        changes+=int(np.any(h!=g,axis=1).sum())
                        equality+=int(np.sum(np.abs(value-S.at(mu,greedy).mean(1))<1e-11))
                        for name,q in (('independent',u),('map',g),('greedy',greedy),('hamming',h)):
                            legal=S.connected(q,n,m)
                            own=S.at(mu,q).mean(1);real=S.at(p,q).mean(1)
                            assert S.at(f.ok,q).all()
                            if name!='independent':
                                assert legal.all()
                                assert (own<=value+1e-11).all() and (real<=bound+1e-11).all()
                            true_mass=np.exp(S.at(z,q).sum(1)*math.log(2)-true_ln)*legal
                            metrics=np.array([own,real,legal,(q==y[:,ti]).mean(1),
                                (q==y[:,ti]).all(1),true_mass,np.any(q!=g,axis=1)]).T
                            buf[arm,name].append(metrics)
                cols=('own_expected_role','true_expected_role','legal','sampled_role','sampled_exact','true_graph_probability','differs_from_map')
                out[str(seed)+'_'+teacher]={arm:{name:dict(zip(cols,np.concatenate(buf[arm,name]).mean(0)))for name in ('independent','map','greedy','hamming')}for arm in (*G.ARMS,'oracle')}
    return dict(results=out,policy_count=4608*2*7,greedy_within_1em11_of_fitted_hamming=equality,changes_vs_map=changes)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--held',type=Path);p.add_argument('--archive',type=Path);a=p.parse_args()
    d=audit(a.held or a.out.with_name('d12xa3-cgdata.held.jsonl'),a.archive or a.out.with_name('d12xa3-cgpred.npz'))
    a.out.write_text(json.dumps(dict(route='post hoc fixed-distribution legal Bayes action controls',source_sha=H(Path(__file__)),npz=S.NPZ,held=M.HASH['held'],toy=toy(),**d),sort_keys=True,indent=1))
