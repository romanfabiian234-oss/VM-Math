"""Recreate the observed fit prefix, invoke the real resume path, verify tensors."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
import torch

import train_polynomial_pointer_compiler as v


def eq(a,b):
    if type(a) != type(b):
        return False
    if torch.is_tensor(a):
        return torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a)==len(b) and all(eq(x,y) for x,y in zip(a,b,strict=True))
    return a==b


def main(a):
    t=process_time()
    observed=json.loads((a.reference/"result.json").read_text())
    meta=observed["config"]
    src=Path(v.__file__)
    ref_path=a.reference/"checkpoint.pt"
    if (v._sha(src)!=meta["protocol_sha256"] or v._sha(a.fixture)!=meta["fixture_sha256"]
            or v._sha(ref_path)!=observed["checkpoint_sha256"]):
        raise ValueError("source, fixture, or checkpoint digest mismatch")
    seed,arm,steps=(meta[k] for k in ("seed","arm","steps"))
    stop=150
    if steps!=350 or a.threads!=1:
        raise ValueError("unsupported audit contract")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model=v.Compiler(arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    pool=v.training_pool(seed)
    history=[]
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"checkpoint.pt"
    if checkpoint.exists():
        raise ValueError("resume audit output is not fresh")
    for step in range(1,stop+1):
        rng=np.random.default_rng(np.random.SeedSequence([705117,seed,step]))
        loss=v.loss(model,[pool[i] for i in rng.integers(0,len(pool),24)])
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%50==0:
            history.append(dict(step=step,loss=float(loss.detach())))
    if history!=observed["history"][:len(history)]:
        raise ValueError("prefix did not reproduce reference")
    v.save(checkpoint,dict(step=stop,contract=meta,history=history,
                           model=model.state_dict(),optimizer=opt.state_dict()))
    prefix_hash=v._sha(checkpoint)
    sys.argv=[str(src),"--fixture",str(a.fixture),"--fixture-sha256",meta["fixture_sha256"],
              "--seed",str(seed),"--arm",arm,"--steps",str(steps),"--out",str(a.out),"--resume"]
    v.main()
    rem=json.loads((a.out/"result.json").read_text())
    if rem["resume_start_step"]!=stop:
        raise ValueError("real entry did not resume from prefix")
    lhs,rhs=(torch.load(p,map_location="cpu",weights_only=True) for p in (ref_path,checkpoint))
    model_equal,opt_equal,held_equal=eq(lhs["model"],rhs["model"]),eq(lhs["optimizer"],rhs["optimizer"]),observed["results"]==rem["results"]
    out=dict(stop_step=stop,finish_step=steps,arm=arm,seed=seed,model_equal=model_equal,
             optimizer_equal=opt_equal,held_equal=held_equal,prefix_sha256=prefix_hash,
             source_sha256=sha256(src.read_bytes()).hexdigest(),cpu_seconds=process_time()-t,
             held_cases=rem["results"]["total"],held_exact=rem["results"]["exact"],
             gate=model_equal and opt_equal and held_equal)
    tmp=a.out/"resume.tmp";tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out/"resume.json")
    print(json.dumps(out))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("reference","fixture","out"):
        p.add_argument("--"+n,required=True,type=Path)
    p.add_argument("--threads",choices=(1,),type=int,default=1)
    main(p.parse_args())
