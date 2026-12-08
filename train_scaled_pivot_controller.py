"""Learn pivot policy only on 1–3 rows; test novel diagrams with up to eight rows."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_value_support_verifier import atom,document_hash
from scaled_pivot_controller import CAP,PivotModel

N=520


def pivot(a):
    if 2 in a:return a.index(2)
    if 1 in a:return a.index(1)
    return -1


def inputs(n):
    a=list(product((0,1,2),repeat=n));x=np.zeros((len(a),2*CAP),dtype=np.float32);yy=[];cc=[];tt=[]
    for i,row in enumerate(a):
        x[i,:n]=[k>0 for k in row];x[i,CAP:CAP+n]=[k==2 for k in row];yy.append(pivot(row))
        for j,k in enumerate(row):
            prefix=row[:j];p=pivot(prefix)
            cc.append([p>=0,p>=0 and prefix[p]==2,k>0,k==2])
            tt.append(pivot(row[:j+1])==j)
    return a,torch.tensor(x),torch.tensor([y if y>=0 else CAP for y in yy]),torch.tensor(cc,dtype=torch.float32),torch.tensor(tt,dtype=torch.long)


def fit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=PivotModel();sub=m.recurrent if a.mode=="recurrent" else m.dense
    o=torch.optim.AdamW(sub.parameters(),lr=.022,weight_decay=.0001)
    panels={n:inputs(n) for n in range(1,CAP+1)}
    cfg=dict(version=1,seed=a.seed,mode=a.mode,steps=N,max_fit_n=3,capacity=CAP,
        params=sum(x.numel() for x in sub.parameters()),training_seal=document_hash([panels[n][0] for n in (1,2,3)]),
        code={p:sha256(Path(p).read_bytes()).hexdigest() for p in
              (Path(__file__).name,"scaled_pivot_controller.py")})
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";history=[];start=0
    if a.resume:
        z=torch.load(cp,weights_only=True,map_location="cpu")
        if z["contract"]!=cfg or not 0<z["step"]<=N:raise ValueError("resume contract")
        m.load_state_dict(z["model"]);o.load_state_dict(z["optimizer"]);history=z["history"];start=z["step"]
    elif cp.exists():raise FileExistsError(cp)
    x=torch.cat([panels[n][1] if a.mode=="dense" else panels[n][3] for n in (1,2,3)])
    y=torch.cat([panels[n][2] if a.mode=="dense" else panels[n][4] for n in (1,2,3)])
    t=perf_counter();c=process_time()
    for j in range(start+1,N+1):
        loss=F.cross_entropy(sub(x),y)
        o.zero_grad(set_to_none=True);loss.backward();o.step()
        if j%130==0:
            history.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=history))
    m.eval();sel=m.selector(a.mode);totals={};errors={}
    for n,(rows,xx,yy,_,_) in panels.items():
        if a.mode=="dense":
            with torch.inference_mode():ana=sub(xx).argmax(1).tolist()
            ans=(y if y<CAP else -1 for y in ana)
        else:
            ans=(sel([k>0 for k in r],[k==2 for k in r]) for r in rows)
        bad=[]
        for rr,res in zip(rows,ans):
            ref=pivot(rr)
            if ref!=res:bad.append((rr,ref,res))
        totals[n]=dict(n=len(rows),exact=len(rows)-len(bad),last_slot_misses=sum(r[1]>=3 for r in bad))
        errors[n]=bad[:26]
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    atom(a.out/"result.json",dict(config=cfg,history=history,results=totals,bounded_examples=errors,
        weights_sha256=sha256(w.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t))
    print(json.dumps(totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",choices=(37,83),type=int,required=True);p.add_argument("--threads",default=1,type=int)
    p.add_argument("--mode",choices=("dense","recurrent"),required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true");fit(p.parse_args())
