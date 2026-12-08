"""Post-hoc finite-state certificate; no lookup table used in neural inference."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_affine_register_transfer import load,predicts
from train_neural_affine_register import P,sample


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    mod=args.modulus
    operators=tuple((o,k) for o in range(4) for k in range(0 if o<2 else 1,mod))
    bank=[(s,o,k) for s in range(mod) for o,k in operators]
    assert len(bank)==len(set(bank))==mod*(4*mod-2)
    src=torch.tensor(bank).T.contiguous()
    x,op,k=src
    panel=(x,op[:,None],k[:,None])
    # The offline division label is the unique candidate y with k*y=x.
    # All other reference operations are computed directly as integers.
    values=[(s+a)%mod if o==0 else (s-a)%mod if o==1 else (s*a)%mod if o==2 else
            next(y for y in range(mod) if a*y%mod==s) for s,o,a in bank]
    y=torch.tensor(values,dtype=torch.long)
    data={}
    for length,n in ((32,512),(128,256),(512,128)):
        batch,raw=sample(length,n,np.random.default_rng(np.random.SeedSequence([110982,length])),"long",modulus=mod)
        data[str(length)]=(batch,sha256(json.dumps(raw,separators=(",",":")).encode()).hexdigest())
    results={}
    for file in args.weights:
        net,c=load(file)
        if c.get("modulus",P)!=mod:raise ValueError("wrong modulus for certificate")
        by_stage={"feedback":c["arm"],"teacher":c.get("training_state","free")}
        key=f'{c["seed"]}:{by_stage.get(args.study,c.get("ring","none"))}'
        if key in results:raise ValueError("duplicate artifact")
        by={}
        for route in ("soft","hard"):
            note=perf_counter()
            pred=predicts(net,panel,route).flatten()
            z=pred.eq(y)
            misses=[dict(start=s,operation=o,arg=k,expected=int(y[i]),observed=int(pred[i]))
                    for i,(s,o,k) in enumerate(bank) if not bool(z[i])]
            by[route]=dict(primitive_correct=int(z.sum()),primitive_rows=len(y),
                           failures=misses,finite_state_certified=route=="hard" and not misses,
                           primitive_score_seconds=perf_counter()-note,rollouts={})
            # This finite check certifies the abstract hard-feedback map.
            # Test actual batched rollout too, to catch numerical/logic drift.
            for name,((u,m,a,target),dg) in data.items():
                t=perf_counter()
                p=predicts(net,(u,m,a),route)
                timing=perf_counter()-t
                h=p.eq(target)
                by[route]["rollouts"][name]=dict(rows=len(u),full=int(h.all(1).sum()),final=int(h[:,-1].sum()),
                        input_sha256=dg,pred_sha256=sha256(p.numpy().tobytes()).hexdigest(),seconds=timing)
        results[key]=dict(weights_sha256=sha256(file.read_bytes()).hexdigest(),routes=by)
    pairs={"feedback":("hard","soft"),"ring":("ordered","scrambled"),"dual":("dual","dual-scrambled"),"routed":("dual-routed","dual-shared"),"teacher":("free","teacher")}
    wanted={f"{seed}:{arm}" for seed in (37,83) for arm in pairs[args.study]}
    if set(results)!=wanted:raise ValueError("missing planned model")
    return dict(modulus=mod,prim_input_sha256=sha256(src.numpy().tobytes()).hexdigest(),
                prim_target_sha256=sha256(y.numpy().tobytes()).hexdigest(),results=results,
                scope="typed nonzero division and residue inputs, finite learned transition map; no lookup fallback",
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--modulus",type=int,choices=(17,31),default=17)
    p.add_argument("--study",choices=("feedback","ring","dual","routed","teacher"),default="feedback")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs=4)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
