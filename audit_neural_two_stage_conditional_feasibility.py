"""Offline preflight: prove proposed conditional outer rules add new behaviors."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from audit_hidden_rule_induction_reference import grammar,evaluate_rule
from vm_hidden_rule_two_stage_reference import DOMAIN,catalog

OUTER=(
    (0,1,2,"+","third","lt",0,1),
    (0,1,2,"-","zero","eq",4,0),
    (0,1,2,"-","third","le",0,4),
)


def run(seed):
    inner=np.asarray([[evaluate_rule(rule,x) for x in DOMAIN] for _,rule in grammar()],dtype=np.int8)
    old,_=catalog()
    more=[]
    for g in OUTER:
        lookup=np.asarray([[evaluate_rule(g,(y,x[0],x[1])) for x in DOMAIN]
                           for y in range(-7,8)],dtype=np.int8)
        more.append(lookup[inner+7,np.arange(len(DOMAIN))])
    combo=np.concatenate((old,*more),axis=0)
    assert combo.min()>=-7 and combo.max()<=7
    bank,back=np.unique(combo,axis=0,return_inverse=True)
    existing=np.zeros(len(bank),dtype=bool);existing[back[:len(old)]]=True
    novel=np.flatnonzero(~existing)
    rng=np.random.default_rng(seed)
    count=Counter()
    n=min(128,len(novel))
    for i in rng.choice(novel,n,replace=False):
        target=bank[i]
        solved=False
        for _ in range(24):
            points=rng.choice(len(DOMAIN),6,replace=False)
            aligned=(bank[:,points]==target[points]).all(1)
            if (aligned&existing).any():continue
            options=(bank[aligned].max(0)==bank[aligned].min(0))
            options[points]=False
            no_copy=options&~np.isin(target,target[points])
            if no_copy.any():
                count["determined_no_old_support_no_copy"]+=1
                solved=True
                break
        if not solved:count["not_found_in_small_probe"]+=1
    return dict(previous_behaviors=len(old),new_conditional_syntax=len(OUTER)*len(inner),
                union_behaviors=len(bank),additional_behaviors=len(novel),
                sampled_source_behaviors=n,rng_seed=seed,
                bounded_preflight=dict(count),outer_descriptors=OUTER,
                scope="offline proposal feasibility only; no learned inference or held benchmark")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=3883)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    c,w=process_time(),perf_counter()
    z=dict(results=run(a.seed),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    q=a.out.with_suffix(".tmp");q.write_text(json.dumps(z,indent=2,allow_nan=False)+"\n");q.replace(a.out)
    print(json.dumps(z))
