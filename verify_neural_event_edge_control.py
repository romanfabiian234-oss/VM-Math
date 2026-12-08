"""A small train-only proof that the matched control isolates auxiliary gradients."""
import argparse
from pathlib import Path
from time import process_time
import json

import torch

from train_neural_event_edge_linker import EventEdgeLinker, collate, encode_row, objective
from train_value_support_verifier import atom


def run(data, out, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    start = process_time()
    training = json.loads(data.read_bytes())["rows"]
    rows = [encode_row(x, supervised=True) for x in training[:12]]
    batch = collate(rows)
    torch.manual_seed(31)
    model = EventEdgeLinker()
    trunk = tuple(p for k,p in model.named_parameters() if not k.startswith("aux_"))
    heads = tuple(p for k,p in model.named_parameters() if k.startswith("aux_"))
    summary={}
    for arm in ("detached","linked"):
        full,parts,scores=objective(model,batch,arm)
        # Compute the auxiliary gradient directly, not as the difference
        # of two autograd results (which can obscure exact zero by rounding).
        aux=sum(parts[1:])/3
        g=torch.autograd.grad(aux,(*trunk,*heads),allow_unused=True)
        alive=lambda a:sum(x is not None and bool(torch.count_nonzero(x)) for x in a)
        summary[arm]=dict(trunk_nonzero=alive(g[:len(trunk)]),aux_nonzero=alive(g[len(trunk):]),
                          losses=[float(p.detach()) for p in parts])
        if arm=="detached":
            control=scores.detach().clone()
        elif not torch.equal(control,scores):
            raise ValueError("both software arms must have identical initial predictions")
    if (summary["detached"]["trunk_nonzero"]!=0 or not summary["linked"]["trunk_nonzero"]
            or not summary["linked"]["aux_nonzero"] or not summary["detached"]["aux_nonzero"]
            or summary["linked"]["losses"]!=summary["detached"]["losses"]):
        raise ValueError("gradient control is not matched")
    atom(out,dict(results=summary,cpu_seconds=process_time()-start,gate=True))
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    run(a.data,a.out,a.threads)
