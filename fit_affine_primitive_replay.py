"""Matched replay on known finite training transitions; long sequences are sealed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_affine_register_transfer import load,predicts
from learned_arithmetic_chain import save
from train_neural_affine_register import sample,sequence_labels


MOD=31
MODES=("uniform","priority")
STEPS=400


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    net,base=load(a.base)
    if (base.get("modulus"),base.get("ring"),base.get("training_state"),base["steps"])!=(31,"dual-routed","teacher",1600):
        raise ValueError("wrong base transition model")
    raw=tuple((s,o,k) for s in range(MOD) for o in range(4) for k in range(0 if o<2 else 1,MOD))
    x,o,k=torch.tensor(raw).T.contiguous()
    y=torch.tensor([sequence_labels(s,((o,k),),MOD)[0][0] for s,o,k in raw])
    with torch.no_grad():
        l=torch.cat([net(x[j:j+128],o[j:j+128,None],k[j:j+128,None],"hard")[:,0]
                     for j in range(0,len(y),128)])
        loss=F.cross_entropy(l,y,reduction="none").numpy()
    # Always compute the frozen priority for both arms, even the control.
    tails=np.lexsort((np.arange(len(loss)),loss))[-len(loss)//4:]
    o=o[:,None];k=k[:,None]
    cert=[(d,sample(d,n,np.random.default_rng(np.random.SeedSequence([171126,d,n])),"long",modulus=MOD))
          for d,n in ((64,512),(256,256),(512,128))]
    cfg=dict(base,primitive_replay=a.mode,primitive_replay_update_count=STEPS,primitive_replay_lr=.001,
             primitive_replay_original_sha256=sha256(a.base.read_bytes()).hexdigest(),
             primitive_replay_priority_sha256=sha256(tails.tobytes()).hexdigest())
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    cp=a.out/"resume.pt";a.out.mkdir(parents=True,exist_ok=True)
    if a.resume:
        d=torch.load(cp,map_location="cpu",weights_only=True)
        if d["contract"]!=cfg or not 0<d["step"]<=STEPS:raise ValueError("changed replay")
        net.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old,h=d["step"],d["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,h=0,[]
    net.train()
    for j in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([527137,base["seed"],j]))
        idx=rng.integers(0,len(y),96)
        follow=rng.integers(0,len(tails),48)
        if a.mode=="priority":idx[48:]=tails[follow]
        z=net(x[idx],o[idx],k[idx],"hard")
        loss=F.cross_entropy(z[:,0],y[idx])
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if j%100==0:
            h.append(dict(step=j,loss=float(loss.detach())))
            save(cp,dict(step=j,contract=cfg,history=h,model=net.state_dict(),optimizer=opt.state_dict()))
    net.eval()
    pred=predicts(net,(x,o,k),"hard").flatten()
    fixed=pred.eq(y)
    scores={}
    for n,((v,p,q,target),rows) in cert:
        z=predicts(net,(v,p,q),"hard").eq(target)
        scores[n]=dict(rows=len(v),strict=int(z.all(1).sum()),last=int(z[:,-1].sum()),
            inputs_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest())
    score=dict(rows=len(y),correct=int(fixed.sum()),by_operation=[int((fixed&(o[:,0]==i)).sum()) for i in range(4)])
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{n:t.detach().numpy() for n,t in net.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(config=cfg,steps=STEPS,starting_step=old,history=h,terminal=score,unseen_paths=scores,
                weights_sha256=sha256(w.read_bytes()).hexdigest(),wall_seconds=perf_counter()-t,
                cpu_seconds=process_time()-c,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    q=a.out/"result.tmp";q.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");q.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=MODES,required=True)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
