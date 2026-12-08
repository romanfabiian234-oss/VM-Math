"""Fit only the readout of frozen finite-state register features."""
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


def domain():
    raw=[(s,o,k) for s in range(31) for o in range(4) for k in range(0 if o<2 else 1,31)]
    x,o,k=torch.tensor(raw).T.contiguous()
    y=torch.tensor([sequence_labels(s,((i,j),),31)[0][0] for s,i,j in raw])
    return (x,o[:,None],k[:,None]),y


def collect(net,inputs):
    chunks=[]
    obs=[]
    handle=net.out.register_forward_pre_hook(lambda _,z:chunks.append(z[0].detach().clone()))
    try:
        with torch.no_grad():
            for i in range(0,len(inputs[0]),128):
                obs.append(net(*(x[i:i+128] for x in inputs),"hard")[:,0])
    finally:
        handle.remove()
    h=torch.cat(chunks)
    if not torch.allclose(net.out(h),torch.cat(obs),atol=1e-4,rtol=1e-5):
        raise ValueError("capture differs from usual forward")
    return h,torch.cat(obs)


def measure(z,y):
    target=z.gather(1,y[:,None]).squeeze(1)
    other=z.masked_fill(F.one_hot(y,num_classes=31).bool(),-torch.inf).amax(1)
    gap=target-other
    return dict(correct=int(z.argmax(-1).eq(y).sum()),positive=int((gap>0).sum()),
                minimum_margin=float(gap.min()),median_margin=float(gap.median()),
                failures=torch.where(gap<=0)[0].tolist())


def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    net,base=load(a.base)
    if base.get("primitive_replay")!="uniform":raise ValueError("wrong frozen-feature base")
    inputs,y=domain()
    h,old=collect(net,inputs)
    frozen=h.double()
    before=measure(old,y)
    ref={k:t.detach().clone() for k,t in net.state_dict().items()}
    w=net.out.weight.detach().double().clone().requires_grad_(True)
    b=net.out.bias.detach().double().clone().requires_grad_(True)
    opt=torch.optim.LBFGS([w,b],lr=1.,max_iter=125,history_size=20,line_search_fn="strong_wolfe")
    cfg=dict(base,readout_fit="frozen-float64-LBFGS",readout_parent_sha256=sha256(a.base.read_bytes()).hexdigest(),
             readout_regularization=2e-7,readout_fit_blocks=4)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt"
    calls=0
    if a.resume:
        s=torch.load(cp,map_location="cpu",weights_only=True)
        if s["contract"]!=cfg or not 1<=s["step"]<=4:raise ValueError("changed tuning contract")
        with torch.no_grad():
            w.copy_(s["model"]["out.weight"]);b.copy_(s["model"]["out.bias"])
        opt.load_state_dict(s["optimizer"]);prev,hist=s["step"],s["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        prev,hist=0,[]
    def closure():
        nonlocal calls
        calls+=1
        opt.zero_grad(set_to_none=True)
        obj=F.cross_entropy(F.linear(frozen,w,b),y)+2e-7*(w.square().mean()+b.square().mean())
        obj.backward()
        return obj
    if prev>a.stop_after_block:raise ValueError("checkpoint is beyond requested stop")
    for j in range(prev+1,a.stop_after_block+1):
        opt.step(closure)
        stat=measure(F.linear(frozen,w,b).detach(),y)
        hist.append(dict(block=j,correct=stat["correct"],minimum_margin=stat["minimum_margin"]))
        save(cp,dict(step=j,contract=cfg,history=hist,model={"out.weight":w.detach(),"out.bias":b.detach()},optimizer=opt.state_dict()))
    final64=measure(F.linear(frozen,w,b).detach(),y)
    with torch.no_grad():
        net.out.weight.copy_(w);net.out.bias.copy_(b)
    if any(not torch.equal(t,net.state_dict()[k]) for k,t in ref.items() if not k.startswith("out.")):
        raise ValueError("lower features changed")
    h2,z=collect(net,inputs)
    if not torch.equal(h,h2):raise ValueError("one-transition features changed")
    actual=measure(z,y)
    paths={}
    panels=((128,256),(512,128),(1024,64)) if a.stop_after_block==4 else ()
    for n,count in panels:
        (x,o,k,gold),rows=sample(n,count,np.random.default_rng(np.random.SeedSequence([891422,n,count])),"long",modulus=31)
        z=predicts(net,(x,o,k),"hard").eq(gold)
        paths[n]=dict(rows=count,strict=int(z.all(1).sum()),final=int(z[:,-1].sum()),
            inputs_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest())
    path=a.out/"weights.npz"
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                           **{k:t.detach().numpy() for k,t in net.state_dict().items()})
    path.with_suffix(".tmp").replace(path)
    result=dict(config=cfg,completed_blocks=a.stop_after_block,starting_block=prev,initial=before,fitted_float64=final64,deployed_float32=actual,paths=paths,closure_calls=calls,
        history=hist,features_sha256=sha256(h.numpy().tobytes()).hexdigest(),
        weights_sha256=sha256(path.read_bytes()).hexdigest(),wall_seconds=perf_counter()-wall,
        cpu_seconds=process_time()-cpu,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    t=a.out/"result.tmp";t.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n");t.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--stop-after-block",type=int,choices=(1,2,3,4),default=4)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
