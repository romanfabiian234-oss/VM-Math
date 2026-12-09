"""Post-hoc baseline correction: geometry role channels begin after the common prefix."""
import argparse
from collections import Counter
from pathlib import Path
import torch
from torch.nn import functional as F
from train_formalgeo_prereq_binding_v270 import pool,token,tensors,sha_rows,features
from experiment_queue import atomic
def summarize(gaps,ids,books):
    c=Counter();t=Counter();root={}
    for d,i,b in zip(gaps.tolist(),ids,books):
        y=d>1e-7;c[b]+=int(y);t[b]+=int(abs(d)<=1e-7);root[i]=root.get(i,True) and y
    return dict(correct=dict(c),tied=dict(t),whole_groups=sum(root.values()))
def run(a):
    torch.set_num_threads(a.threads)
    tr,te=pool(a.source,a.geom_train)
    vocab={k:j+1 for j,k in enumerate(sorted({token(x)[0] for _,_,ps in tr for p in ps for x in p}))}
    x,n,y,_,_=tensors(tr,vocab,'binding')
    q,m,w,ids,books=tensors(te,vocab,'binding')
    def diff(x,y): return x[torch.arange(len(y)),y]-x[torch.arange(len(y)),1-y]
    tx=diff(x,y);hx=diff(q,w)
    # Predetermined geometric argument heuristics, no fitting.
    strong=[]
    tail=hx.shape[1]-4*4*4
    assert features("x(1,AB)","y(1,AX)","binding")[tail:tail+4]==[0.25,0.0,1.0,0.0]
    for j in (1,2,3):
        strong.append(hx[:,tail+j::4].sum(dim=1))
    # L2-regularized least squares fit exclusively on source-training pair differences.
    mat=tx.double();sol=torch.linalg.solve(mat.T@mat+torch.eye(mat.shape[1],dtype=mat.dtype),mat.sum(0))
    ridge=hx.double()@sol
    methods={k:summarize(g,ids,books) for k,g in zip(('identical_slots','first_endpoints','last_endpoints','train_only_ridge'),strong+[ridge])}
    return dict(methods=methods,held_pairs=len(q),held_roots=len(te),input_hashes=[sha_rows(tr),sha_rows(te)],
      scope='post-hoc diagnostic on V270 panel seen as prior aggregate; not additional untouched evaluation')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','geom_train','out'):p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();atomic(a.out,run(a))
