"""Offline estimate of stale pointers recoverable without numeric-value aliases."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time
import resource

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_reachable_supervision import role
from learned_gsm_baseline import read
from learned_trace_planner import LIMIT,MENTIONS
from neural_first_branch import pack
from neural_trace_corpus import annotation,mentions
from train_constant_planner import CORE,batch,prepare


def lineage(gen,gold,visible, constants):
    """Match only ordered trees with identical physical leaves, plus +/* swaps.

    Each gold operand may list multiple valid leaves from the existing annotation.
    Report structural compatibility, not natural-language correctness or an answer.
    Never infer equivalence based on the value of a register.
    """
    leaves=tuple(range(visible))+tuple(range(MENTIONS,MENTIONS+constants))
    live={i:("leaf",i) for i in leaves}

    @lru_cache(maxsize=None)
    def matches(node,key):
        if key<CORE:
            return node==("leaf",key) and key in leaves
        i=key-CORE
        if node[0]=="leaf" or not 0<=i<len(gold):
            return False
        op,left,right=gold[i]
        if node[0]!=op:
            return False
        def sides(a,b):
            return any(matches(a,k) for k in left) and any(matches(b,k) for k in right)
        a,b=node[1:]
        return sides(a,b) or (op in (0,2) and sides(b,a))

    def candidates(refs):
        here=tuple(s for s in refs if s in live and matches(live[s],s))
        if here:return here,False
        regs=tuple(k for k in refs if k>=CORE)
        moved=tuple(s for s,node in live.items() if s>=CORE and s not in refs
                    and any(matches(node,k) for k in regs))
        return moved,bool(moved)

    for j,(_,l,r) in enumerate(gold):
        o,x,y=gen[j]
        if o==4:
            # At the current step the pointer bank is still available even if
            # the planner decides to stop. Remaining steps have no live bank.
            l0,l1=candidates(l);r0,r1=candidates(r)
            yield bool(l0 and r0 and not l1 and not r1),bool(
                len(l0)==len(r0)==1 and (l1 or r1)),True
            for _ in range(j+1,len(gold)):
                yield False,False,False
            break
        l0,l1=candidates(l);r0,r1=candidates(r)
        yield bool(l0 and r0 and not l1 and not r1),bool(
            len(l0)==len(r0)==1 and (l1 or r1)),True
        if 0<=o<4 and x in live and y in live:
            live[CORE+j]=(o,live[x],live[y])


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    start,cpu=perf_counter(),process_time()
    vocab,constants,d,ids=prepare(a.gsm,include_source_ids=True)
    raw=read(a.gsm,"train")
    ix=ids["enhanced"][a.partition][:a.limit]
    if set(ids["enhanced"]["train"])&set(ids["enhanced"]["held"]):
        raise ValueError("contaminated source split")
    rows=d["enhanced"][a.partition][:len(ix)]
    side=[]
    for i in ix:
        q=raw[i]["question"]
        _,ref=annotation(q,raw[i]["answer"],word_numbers=True,constants=constants)
        side.append(([v for _,v in mentions(q,words=True)],[z.result for z in ref]))
    out=[]
    for p in a.weights:
        net,w,c=load_checkpoint(p)
        if w!=vocab or c.get("triplets")!="reconciled":
            raise ValueError("wrong weight contract")
        counts=Counter()
        for k in range(0,len(rows),64):
            group=rows[k:k+64]
            x,h,m,*_=batch([(t,v,[]) for t,v,_ in group],np.arange(len(group)))
            for j,(trace,(_,_,ref)) in enumerate(zip(pack(*net(x,h,m,LIMIT)),group,strict=True)):
                seen,tgt=side[k+j]
                info,*_=role(trace,ref,seen,constants,tgt)
                sides=lineage(trace,ref,len(seen),len(constants))
                for (dims,num,_),(same,moved,active) in zip(info,sides,strict=True):
                    if "uses_register" not in dims:continue
                    counts["labels"]+=1
                    counts["numeric_current"]+=num
                    counts["lineage_current"]+=same and num
                    counts["numeric_collision_or_tree_variant"]+=num and not same
                    counts["numeric_stale_live"]+=active and not num
                    counts["unique_lineage_remap_of_live_stale"]+=active and not num and moved
                    counts["lineage_remap_with_numeric_current"]+=num and moved
        eligible=counts["unique_lineage_remap_of_live_stale"]
        live=counts["numeric_stale_live"]
        out.append(dict(seed=c["seed"],weights_sha256=sha256(p.read_bytes()).hexdigest(),counts=counts,
                        fit_worth_testing=bool(live and 20*eligible>=live and eligible>=20)))
    return dict(partition=a.partition,rows=len(rows),results=out,
                source_ids_sha256=sha256(json.dumps(ix,separators=(",",":")).encode()).hexdigest(),
                wall_seconds=perf_counter()-start,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--partition",choices=("train","held"),default="train")
    p.add_argument("--limit",type=int,default=1200)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("weights",type=Path,nargs="+")
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
