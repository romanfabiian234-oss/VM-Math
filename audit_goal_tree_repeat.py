"""One predeclared soft cost for previously selected leaves, no bans or fitting."""
import argparse
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny
from audit_goal_tree import fractions,relation_ref,score
from audit_goal_tree_routes import measure
from audit_neural_plan_execution import arithmetic
from audit_relation_pairs import load as load_relations
from audit_tree_scope import catalog
from learned_division_selector import Ranker
from learned_goal_tree import batch_inputs,pack_question,unroll
from learned_gsm_baseline import read
from train_goal_tree import restore_public


class View:
    def __init__(self,net,penalty):
        self.net,self.penalty=net,penalty

    def free(self,*batch):
        return self.net.free(*batch,repeat_penalty=self.penalty)


@torch.inference_mode()
def repeat_count(net,v,rows):
    lookup={w:i for i,w in enumerate(v)}
    counts=np.zeros(2,dtype=np.int64)
    for i in range(0,len(rows),48):
        part=rows[i:i+48]
        z=batch_inputs([pack_question(x[0],lookup) for x in part])
        for node,(_,_,tree) in zip(net.free(*z),part,strict=True):
            c=measure(unroll(node)[1],tree)
            counts+=np.array([c["reference_distinct_leaf_rows"],c["predict_repeated_in_distinct_rows"]])
    return list(map(int,counts))


def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    d,_=catalog(a.gsm,("held",))
    held=[(q,fractions(r),t) for _,q,r,t in d["held"]]
    gsm=[(x["question"],fractions(x["answer"]),None) for x in read(a.gsm,"test")]
    authored=[(x["question"],fractions(x["answer"]),relation_ref(x["plan"]))
                for x in load_relations(Path("data/neurally_sealed_relations.json"),Deny(()))]
    core=arithmetic(Path("checkpoints/neural-digit37-pairs.npz"))
    div=Ranker()
    with np.load("checkpoints/neural-division-select37.npz",allow_pickle=False) as z:
        div.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    model,v,meta=restore_public(a.weights)
    if meta["route"]!="previous": raise ValueError("fixed reference route only")
    data={}
    caches={k:{} for k in ("held","gsm","relations")}
    for rate in (0.,.75):
        runner=View(model,rate)
        result={k:score(runner,v,t,core,div,k=="relations",cache=caches[k])
                for k,t in (("held",held),("gsm",gsm),("relations",authored))}
        data[str(rate)]=dict(panels=result,repeated_leaves=repeat_count(runner,v,held))
    return dict(seed=meta["seed"],penalty=.75,results=data,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
