"""Score free trees and finished neural answers without selecting via references."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

import numpy as np
import torch

from audit_aggregate_width import Deny
from audit_neural_plan_execution import arithmetic
from audit_relation_pairs import load as load_relations
from audit_tree_scope import catalog
from batched_neural_math import replay_all
from learned_division_selector import Ranker
from learned_goal_tree import batch_inputs,pack_question,tree_match,unroll
from learned_gsm_baseline import read,separate
from learned_trace_planner import MENTIONS,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE
from train_goal_tree import restore_public


HELD_PIN="55b587980c0bb82439e89ad4d3584b786e1a3cae6a01dc1b76f4c927c92042aa"


def fractions(s):
    try: return Fraction(separate(s)[1].replace(",",""))
    except (ValueError,ZeroDivisionError): return None


def relation_ref(trace):
    def lookup(i):
        if i<CORE: return ("number",(i,))
        a,l,r=trace[i-CORE]
        return ("operator",a,lookup(l),lookup(r))
    return lookup(CORE+len([p for p in trace if p[0]!=4])-1)


@torch.inference_mode()
def score(net,vocab,panel,core,division,pairs=False,cache=None):
    v={k:i for i,k in enumerate(vocab)}
    ready=[]
    scopes=Counter()
    for i,(q,ref,t) in enumerate(panel):
        text=pack_question(q,v)
        seen=[z for _,z in mentions(q,words=True)]
        if not 2<=len(seen)<=MENTIONS or len(text[0])>WORDS:
            scopes["outside_text_scope"]+=1
            continue
        ready.append((i,text,seen,ref,t))
    answers=set()
    full=set()
    roots=0
    ops=Counter()
    for i in range(0,len(ready),48):
        group=ready[i:i+48]
        batch=batch_inputs([item[1] for item in group])
        predictions=[unroll(z) for z in net.free(*batch)]
        observed=replay_all([line for line,_ in predictions],[row[2] for row in group],[],CORE,
                            core,division,cache=cache)
        for (idx,_,_,ref,want),(plan,tree),(phase,value) in zip(group,predictions,observed,strict=True):
            ops[sum(row[0]!=4 for row in plan)]+=1
            scopes[phase]+=1
            if phase=="finished" and ref is not None and value==ref: answers.add(idx)
            if want is not None:
                roots+=int(tree[1]==want[1])
                if tree_match(tree,want): full.add(idx)
    result=dict(rows=len(panel),entered_planner=len(ready),correct_answer=len(answers),exact_tree=len(full),
                correct_root_operator=roots,route_status=scopes,predicted_operations=ops,
                correct_answer_indices=sorted(answers),exact_tree_indices=sorted(full))
    if pairs:
        result["correct_pairs"]=sum(i in answers and i+1 in answers for i in range(0,len(panel),2))
        result["exact_tree_pairs"]=sum(i in full and i+1 in full for i in range(0,len(panel),2))
    return result


def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    inputs,stats=catalog(a.gsm,("held",))
    if stats["held"]["checked_tree_targets_sha256"]!=HELD_PIN: raise ValueError("unknown held targets")
    held=[(q,fractions(r),t) for _,q,r,t in inputs["held"]]
    outside=[(x["question"],fractions(x["answer"]),None) for x in read(a.gsm,"test")]
    sealed=load_relations(a.relations,Deny(()))
    authored=[(x["question"],fractions(x["answer"]),relation_ref(x["plan"])) for x in sealed]
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic bundle")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    previous=None
    vocab=None
    results={}
    panels={"held":held,"relations":authored,"gsm":outside}
    stacks={k:{} for k in panels}
    for file,route in zip((a.previous,a.parent),("previous","parent"),strict=True):
        net,v,c=restore_public(file)
        if c["route"]!=route: raise ValueError("unexpected probe arm")
        joint={k:v for k,v in c.items() if k!="route"}
        if previous is not None and (joint!=previous or vocab!=v): raise ValueError("arms not matched")
        previous,vocab=joint,v
        results[route]=dict(config=c,weights_sha256=sha256(file.read_bytes()).hexdigest(),
                            scores={k:score(net,v,p,core,division,k=="relations",stacks[k])
                                    for k,p in panels.items()})
    old,new=[results[x]["scores"] for x in ("previous","parent")]
    gate=(new["held"]["exact_tree"]-old["held"]["exact_tree"]>=5 and
          new["held"]["correct_answer"]>=old["held"]["correct_answer"] and
          new["gsm"]["correct_answer"]>=old["gsm"]["correct_answer"]-2 and
          any(new[k]["correct_answer"]>old[k]["correct_answer"] for k in ("gsm","relations")))
    return dict(seed=previous["seed"],results=results,pass_seed_gate=gate,held_program_sha256=HELD_PIN,
                relations_sha256=sha256(a.relations.read_bytes()).hexdigest(),
                gsm_test_sha256=sha256((a.gsm/"test.jsonl").read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","previous","parent"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--relations",type=Path,default=Path("data/neurally_sealed_relations.json"))
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
