"""Read frozen trajectories without teacher prefixes on held and ordinary tasks."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_asdiv_neural import verified_rows
from audit_constant_planner_external import evaluate,goal_pairs,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_question_sensitivity import source
from learned_division_selector import Ranker
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT,MENTIONS
from neural_first_branch import pack,same_reference
from neural_paired_metrics import paired_changes
from train_constant_planner import CORE,batch,prepare


@torch.no_grad()
def held_traces(model,held,reference):
    net,words,cfg=model
    total=dict(full_program=0,first_action=0,second_action=0,op_first=0,eligible_second=0)
    have_kinds=bool(cfg.get("operand_kind"))
    if have_kinds:
        total.update(kind_both=0,kind_rows=0)
    for i in range(0,len(held),48):
        part=held[i:i+48]
        tok,pos,vis,op,l,r=batch(part,np.arange(len(part)))
        out=net(tok,pos,vis,LIMIT,with_kind=have_kinds)
        plans=pack(*out[:3])
        if have_kinds:
            real=(op>=0)&(op<4)
            t=op[real]
            z=out[3][:,:op.shape[1]][real][torch.arange(len(t)),t].argmax(-1)
            def classes(y):
                k=y[real]
                return torch.stack((k[:,:MENTIONS].any(1),k[:,MENTIONS:CORE].any(1),k[:,CORE:].any(1)),1)
            ids=torch.arange(len(t))
            total["kind_both"]+=int((classes(l)[ids,z//3]&classes(r)[ids,z%3]).sum())
            total["kind_rows"]+=len(t)
        for z,r in zip(plans,reference[i:i+48],strict=True):
            total["full_program"]+=int(same_reference(z,r))
            total["op_first"]+=int(z[0][0]==r[0][0])
            for j,k in enumerate(("first_action","second_action")):
                if j>=len(r):continue
                if j==1:
                    total["eligible_second"]+=1
                o,left,right=z[j]
                g,l,q=r[j]
                total[k]+=int(o==g and ((left in l and right in q)or(o in(0,2)and left in q and right in l)))
    return total


def run(a):
    torch.set_num_threads(a.threads)
    started=time.perf_counter()
    original=read(a.gsm,"train")
    v,c,data,ids=prepare(a.gsm,include_source_ids=True)
    h=data["enhanced"]["held"]
    ht=[row[2] for row in h]
    held=[original[i] for i in ids["enhanced"]["held"]]
    core=arithmetic(a.arithmetic)
    rank=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("arithmetics mismatch")
        rank.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    paths={}
    for path in a.weights:
        obj=load_checkpoint(path)
        assert obj[1]==v
        cfg=obj[2]
        key=f'{cfg["seed"]}_{cfg.get(a.family,"base")}'
        if key in paths:
            raise ValueError("duplicate arm")
        paths[key]=(path,obj)
    sources={"gsm":read(a.gsm,"test"),"svamp":[dict(question=r["Body"]+" "+r["Question"],
             answer=f'#### {r["Answer"]}') for r in source(a.svamp)],
             "asdiv":verified_rows(a.asdiv,a.gsm)[0],"goals":goal_pairs(),"held":held}
    scores={k:dict(trace=held_traces(o,h,ht)) for k,(_,o) in paths.items()}
    changes={}
    for name,rows in sources.items():
        cache={}
        correct={}
        for key,(p,o) in paths.items():
            item=evaluate(p,rows,core,rank,pairs=name=="goals",with_indices=True,offline=False,
                          arith_cache=cache,batch_size=80,loaded=o)
            correct[key]=set(item.pop("verified_indices")["neural"])
            scores[key][name]=item
        changes[name]={}
        for seed in (37,83):
            c0,c1={"trajectory":("predicted","prefix"),"operand_kind":("aux","linked"),
                   "query_reread":("whole","query"),"repair_curriculum":("matched","mined")}[a.family]
            b,p=f"{seed}_{c0}",f"{seed}_{c1}"
            changes[name][str(seed)]=paired_changes(correct[b],correct[p])
    return dict(results=scores,changes=changes,held_ids_sha256=sha256(json.dumps(
                ids["enhanced"]["held"],separators=(",",":")).encode()).hexdigest(),
                wall_seconds=time.perf_counter()-started)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--svamp",type=Path,required=True)
    p.add_argument("--asdiv",type=Path,required=True)
    p.add_argument("--family",choices=("trajectory","operand_kind","query_reread","repair_curriculum"),default="trajectory")
    p.add_argument("--threads",type=int,choices=(1,2,3),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    p.add_argument("weights",type=Path,nargs=6)
    print(json.dumps(run(p.parse_args()),indent=2))
