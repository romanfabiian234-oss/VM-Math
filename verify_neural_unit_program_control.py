"""Confirm exact matched initial scores and isolate auxiliary unit gradients."""
import argparse
import json
from pathlib import Path
from time import process_time

import torch

from train_neural_unit_program_linker import UnitProgramLinker,collate,encode_row,objective
from train_value_support_verifier import atom
from vm_unit_program_training_data import training_rows


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    t=process_time()
    raw=training_rows(a.seed,count=12,split="train")
    b=collate([encode_row(r,supervised=True) for r in raw])
    torch.manual_seed(a.seed)
    m=UnitProgramLinker()
    trunk=tuple(p for k,p in m.named_parameters() if not k.startswith("aux_"))
    heads=tuple(p for k,p in m.named_parameters() if k.startswith("aux_"))
    results={}
    for a0 in ("detached","linked"):
        loss,parts,z=objective(m,b,a0)
        grads=torch.autograd.grad(sum(parts[1:]),(*trunk,*heads),allow_unused=True)
        def has(g):return sum(x is not None and bool(torch.count_nonzero(x)) for x in g)
        results[a0]=dict(loss=float(loss.detach()),parts=[float(p.detach()) for p in parts],
            shared_nonzero=has(grads[:len(trunk)]),heads_nonzero=has(grads[len(trunk):]))
        if a0=="detached":
            previous=z.detach().clone()
        elif not torch.equal(previous,z):
            raise ValueError("controlled models have differing initial outputs")
    if (results["linked"]["parts"]!=results["detached"]["parts"] or not results["linked"]["shared_nonzero"] or
            results["detached"]["shared_nonzero"] or min(x["heads_nonzero"] for x in results.values())<1):
        raise ValueError("aux gradients not isolated by arm")
    atom(a.out,dict(gate=True,results=results,cpu_seconds=process_time()-t))
    print(json.dumps(results))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",required=True,type=int,choices=(37,83))
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",required=True,type=Path)
    run(p.parse_args())
