"""Fit and exhaustively certify small categorical transition tables from scratch."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from learned_arithmetic_chain import save


PRIMES=(17,31)
SCHEMA="vm-masked-verified-field-cells-v1"


def shapes(p):
    return dict(bit=(p,2),ops=(3,p,p),neg=(p,),inv=(p,))


def exact_targets(p):
    """Offline only: label the complete finite alphabet, not holdouts."""
    a=np.arange(p,dtype=np.int64)
    x,y=a[:,None],a[None,:]
    inverse=np.asarray([p]+[pow(v,-1,p) for v in range(1,p)],dtype=np.int64)
    return dict(bit=(2*x+np.arange(2))%p,ops=np.stack(((x+y)%p,(x-y)%p,(x*y)%p)),
                neg=(-a)%p,inv=inverse)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


class Cells(nn.Module):
    """Independent categorical logits per transition, no hardcoded values."""
    def __init__(self):
        super().__init__()
        self.logits=nn.ParameterDict({f"p{p}_{name}":nn.Parameter(torch.randn(*shape,p+1)*.05)
                                      for p in PRIMES for name,shape in shapes(p).items()})


def _atomic_npz(p,**arrays):
    tmp=p.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**arrays)
    tmp.replace(p)


def _equal(a,b):
    if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
        return isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,type(a)):
        return len(a)==len(b) and all(_equal(x,y) for x,y in zip(a,b,strict=True))
    return type(a) is type(b) and a==b


def load_verified_tables(path,expected_sha256):
    """Read certified read-only tables; arithmetic is by subsequent indexing."""
    path=Path(path)
    if path.stat().st_size>64*1024 or digest(path)!=expected_sha256:
        raise ValueError("field table hash or size differs")
    with np.load(path,allow_pickle=False) as z:
        if set(z.files)!={"metadata"}|{f"p{p}_{k}" for p in PRIMES for k in shapes(p)}:
            raise ValueError("invalid table inventory")
        info=json.loads(str(z["metadata"]))
        if info.get("schema")!=SCHEMA or info.get("verified") is not True:
            raise ValueError("uncertified table metadata")
        result={}
        for p in PRIMES:
            cells={}
            for name,shape in shapes(p).items():
                value=z[f"p{p}_{name}"]
                if value.dtype!=np.uint8 or value.shape!=shape:
                    raise ValueError("invalid categorical transition shape")
                if name=="inv":
                    if value[0]!=p or np.any(value[1:]>=p) or np.any(value[1:]==0):
                        raise ValueError("invalid inverse guard")
                elif np.any(value>=p):
                    raise ValueError("invalid residue")
                cells[name]=np.frombuffer(value.tobytes(),dtype=np.uint8).reshape(shape)
            result[p]=cells
    return result


def run(seed,steps,out):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    t,cpu=perf_counter(),process_time()
    model=Cells()
    opt=torch.optim.AdamW(model.parameters(),lr=.18,weight_decay=.01)
    exact={f"p{p}_{k}":v for p in PRIMES for k,v in exact_targets(p).items()}
    gold={k:torch.from_numpy(v).reshape(-1) for k,v in exact.items()}
    config=dict(schema=SCHEMA,seed=seed,steps=steps,threads=1,learning_rate=.18,primes=list(PRIMES),
                supervised="complete labelled finite transitions",ood_claim=False,
                fitted_parameters=sum(z.numel() for z in model.parameters()),
                code_sha256=digest(Path(__file__)))
    history=[]
    for step in range(1,steps+1):
        loss=torch.stack([F.cross_entropy(v.flatten(end_dim=-2),gold[k]) for k,v in model.logits.items()]).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step==1 or step%8==0 or step==steps:
            history.append(dict(step=step,loss=float(loss.detach()),
                                correct=sum(int((v.argmax(-1).reshape(-1)==gold[k]).sum())
                                            for k,v in model.logits.items())))
    arrays={k:v.detach().argmax(-1).numpy().astype(np.uint8) for k,v in model.logits.items()}
    counts={k:dict(correct=int((v==exact[k]).sum()),total=v.size,
                   truth_sha256=sha256(exact[k].astype(np.uint8).tobytes()).hexdigest(),
                   argmax_sha256=sha256(v.tobytes()).hexdigest()) for k,v in arrays.items()}
    if any(r["correct"]!=r["total"] for r in counts.values()):
        raise ValueError("categorical transitions failed exhaustive certification; nothing exported")
    out.mkdir(parents=True,exist_ok=True)
    ck=out/"checkpoint.pt";w=out/"weights.npz";tbl=out/"tables.npz"
    if any(x.exists() for x in (ck,w,tbl)):
        raise ValueError("refusing overwrite of existing field export")
    save(ck,dict(step=steps,contract=config,history=history,model=model.state_dict(),
                 optimizer=opt.state_dict()))
    _atomic_npz(w,metadata=np.asarray(json.dumps(config,sort_keys=True)),
                **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    _atomic_npz(tbl,metadata=np.asarray(json.dumps(dict(config,verified=True),sort_keys=True)),**arrays)
    restored=torch.load(ck,weights_only=True,map_location="cpu")
    if (restored["step"]!=steps or restored["contract"]!=config or restored["history"]!=history
            or not _equal(restored["model"],model.state_dict())
            or not _equal(restored["optimizer"],opt.state_dict())):
        raise ValueError("native checkpoint readback differs")
    with np.load(w,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))!=config or any(
                not np.array_equal(z[k],v.detach().numpy()) for k,v in model.state_dict().items()):
            raise ValueError("weight readback differs")
    checked=load_verified_tables(tbl,digest(tbl))
    if any(not np.array_equal(v,arrays[f"p{p}_{k}"]) for p,r in checked.items() for k,v in r.items()):
        raise ValueError("table readback differs")
    result=dict(config=config,history=history,results=dict(verified=True,sections=counts,
                total=sum(r["total"] for r in counts.values()),incorrect=0),
                weights_sha256=digest(w),checkpoint_sha256=digest(ck),tables_sha256=digest(tbl),
                checkpoint_readback_exact=True,weights_readback_exact=True,tables_readback_exact=True,
                cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-t)
    tmp=out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(out/"result.json")
    print(json.dumps(result,sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--steps",type=int,default=32)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 8<=a.steps<=96:
        p.error("bounded 8–96 fit updates")
    run(a.seed,a.steps,a.out)


if __name__=="__main__":
    main()
