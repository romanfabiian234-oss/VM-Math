"""Offline tests on distinctly structured sequences with identical affine effects."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from train_neural_affine_register import P,Register,case_body,sequence_labels


def nonlocal_identity(a,b):
    opposite={0:1,1:0,2:3,3:2}
    return opposite[a[0]]==b[0] and a[1]==b[1]


def equivalent(rng,target,used,n):
    ca,cb=target
    for _ in range(500):
        body=case_body(rng,n-2)
        if any(k==(0 if o<2 else 1) for o,k in body):continue
        _,(pa,pb)=sequence_labels(0,body)
        mult=ca*pow(pa,-1,P)%P
        delta=(cb-mult*pb)%P
        if mult==1 or delta==0:continue
        body=body+((2,mult),(0,delta))
        if body in used or any(nonlocal_identity(a,b) for a,b in zip(body,body[1:])):continue
        used.add(body)
        return body
    raise ValueError("could not seal distinct neutral-free composition")


def seal(n,k):
    rng=np.random.default_rng(np.random.SeedSequence([843226,n,k]))
    used=set()
    raw=[]
    gold=[]
    for i in range(k):
        x=i%P
        a=int(rng.integers(2,P))
        b=int(rng.integers(1,P))
        bod=[equivalent(rng,(a,b),used,n) for _ in range(2)]
        keys=[sequence_labels(x,path) for path in bod]
        if any(c!=(a,b) or y[-1]!=(a*x+b)%P for y,c in keys):
            raise ValueError("failed independent canonical composition")
        raw.extend((x,path) for path in bod)
        gold.extend(y for y,_ in keys)
    x=torch.tensor([x for x,_ in raw])
    op=torch.tensor([path for _,path in raw])
    return (x,op[:,:,0].contiguous(),op[:,:,1].contiguous()),torch.tensor(gold),sha256(json.dumps(raw,separators=(",",":")).encode()).hexdigest()


def load(w):
    with np.load(w,allow_pickle=False) as z:
        conf=json.loads(str(z["metadata"]))
        net=Register(modulus=conf.get("modulus",P),ring=conf.get("ring","none"))
        if set(z.files)-{"metadata"}!=set(net.state_dict()):raise ValueError("weights are not the sealed architecture")
        net.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in net.state_dict()})
    return net.eval(),conf


@torch.inference_mode()
def predicts(net,inputs,route):
    return torch.cat([net(*(v[i:i+128] for v in inputs),route).argmax(-1) for i in range(0,len(inputs[0]),128)])


def score(pred,y):
    z=pred.eq(y)
    pair=z.reshape(-1,2,z.shape[-1])
    return dict(rows=len(y),strict=int(z.all(-1).sum()),strict_both=int(pair.all((1,2)).sum()),
        answer_correct=int(z[:,-1].sum()),answer_pairs=int(pair[:,:,-1].all(1).sum()),
        finals_agree=int(pred[:,-1].reshape(-1,2).diff(dim=1).eq(0).sum()),
        final_correct_after_error=int((z[:,-1]&~z.all(-1)).sum()),
        by_step=z.sum(0).tolist(),prediction_sha256=sha256(pred.numpy().tobytes()).hexdigest())


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    inputs,y,dg=seal(12,1024)
    out={}
    for p in a.weights:
        net,c=load(p)
        arm=c["arm"]
        if arm in out or c["steps"]!=1600 or c["seed"]!=a.seed:raise ValueError("unexpected trained weight")
        started=perf_counter()
        pred=predicts(net,inputs,arm)
        delay=perf_counter()-started
        # Replacing the offline answer sheet cannot change inference, which
        # accepts a separate input bundle and has no access to these labels.
        bad=y.roll(1,dims=0)
        changed_score=score(pred,bad)
        fresh=predicts(net,inputs,arm)
        v=score(pred,y)
        if not torch.equal(fresh,pred) or changed_score["prediction_sha256"]!=v["prediction_sha256"]:
            raise ValueError("unreproducible inference or scoring changed predictions")
        out[arm]=dict(v,configuration=c,shuffled_label_strict=changed_score["strict"],
                      predict_seconds=delay,weight_sha256=sha256(p.read_bytes()).hexdigest())
    if set(out)!={"soft","hard"}:raise ValueError("paired check requires both feedback variants")
    return dict(seed=a.seed,results=out,inputs_sha256=dg,gold_sha256=sha256(y.numpy().tobytes()).hexdigest(),
                foil_scope="two distinct neutral-free 12-step chains with the same nontrivial affine map; output collisions counted separately",
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
