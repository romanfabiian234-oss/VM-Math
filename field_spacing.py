"""Test a spacing penalty and independent dev selection on fresh fields."""
import argparse
import json
import math
import resource
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from field_diagnostics import separation
from field_phase import Field, atomic, fitting_data, learn_zero, panel, save, tree


def gap_penalty(angle, fraction=.75):
    """Penalize cyclic neighbor gaps smaller than a fraction of ideal spacing."""
    tau=2*math.pi
    ordered=angle.flatten().remainder(tau).sort().values
    gaps=torch.diff(torch.cat((ordered,ordered[:1]+tau)))
    normalized=gaps/(tau/len(ordered))
    return ((fraction-normalized).relu()**2).sum()


def train(p, zero, data, seed, regularize, steps=400):
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+633)
    m=Field(p,zero)
    opt=torch.optim.Adam(m.parameters(),lr=.035)
    for step in range(steps):
        loss=0
        for op,(a,b,y) in enumerate(data):
            i=torch.randint(len(y),(128,),generator=rng)
            loss=loss+F.cross_entropy(m.phase_logits(a[i],b[i],op),y[i])
        if regularize:
            weight=.25*max(0.,min(1.,(step-80)/80))
            loss=loss+weight*gap_penalty(m.mul.angle)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return m


def select(dev, mode):
    if mode=="joint":
        i=max(range(len(dev)),key=lambda i:sum(dev[i]))
        return i,i
    if mode=="independent":
        return tuple(max(range(len(dev)),key=lambda i:dev[i][op]) for op in range(2))
    raise ValueError(mode)


def run(p, problem, out, weights):
    torch.set_num_threads(1)
    t=time.perf_counter()
    cpu=time.process_time()
    table,split=panel(p,problem)
    zero=learn_zero(table,split==0)
    data=fitting_data(p,table,split,zero,"dual")
    rows=[]
    for seed in (53,137,593):
        for method in ("control","spacing"):
            start=time.process_time()
            bank=[train(p,zero,data,seed+104729*i,method=="spacing") for i in range(4)]
            fit_cpu=time.process_time()-start
            dev=[[atomic(m,table,split,1,o)[0] for o in range(2)] for m in bank]
            for i,m in enumerate(bank):
                save(m,weights/f"spacing-{p}-{problem}-{method}-{seed}-{i}.npz",p,seed+104729*i,problem,400)
            row={"p":p,"problem":problem,"seed":seed,"method":method,"train_cpu_s":fit_cpu,
                 "dev":dev,"minimum_spacing":[[separation(m.add),separation(m.mul)] for m in bank],"modes":{}}
            for mode in ("joint","independent"):
                add,mul=select(dev,mode)
                m=Field(p,zero)
                m.add.load_state_dict(bank[add].add.state_dict())
                m.mul.load_state_dict(bank[mul].mul.state_dict())
                row["modes"][mode]={"chosen":[add,mul],"ops":[atomic(m,table,split,2,o) for o in range(4)],
                                    "inverse_depth6":tree(m,table,split,6,"inverse",problem+2523)}
            rows.append(row)
            out.write_text(json.dumps({"p":p,"problem":problem,"pairs":torch.bincount(split.flatten(),minlength=3).tolist(),
                                       "cpu_s":time.process_time()-cpu,"wall_s":time.perf_counter()-t,
                                       "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                                       "trials":rows},indent=2)+"\n")
            print(seed,method,[(k,v["ops"]) for k,v in row["modes"].items()],flush=True)


if __name__=="__main__":
    parse=argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--p",type=int,choices=(17,31),required=True)
    parse.add_argument("--problem",type=int,required=True)
    parse.add_argument("--out",type=Path,required=True)
    parse.add_argument("--weights",type=Path,required=True)
    cli=parse.parse_args()
    run(cli.p,cli.problem,cli.out,cli.weights)
