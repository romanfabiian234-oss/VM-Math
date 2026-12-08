"""Estimate a clean, same-corpus forward-plan versus root-first tree experiment."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

from learned_gsm_baseline import read
from learned_trace_planner import MENTIONS
from neural_trace_corpus import annotation,mentions
from train_constant_planner import CORE,prepare


class NotTree(ValueError):
    pass


def to_tree(program,allowed_mentions):
    used=set()
    def from_slots(slots,current):
        if not slots:
            raise NotTree("empty_reference")
        literal=[i for i in slots if 0<=i<allowed_mentions]
        previous=[i-CORE for i in slots if CORE<=i<CORE+current]
        if len(literal)+len(previous)!=len(slots):
            raise NotTree("outside_explicit_visible_scope")
        if literal:
            if previous:
                raise NotTree("ambiguous_literal_or_register")
            return ("number",tuple(sorted(set(literal))))
        if len(previous)!=1:
            raise NotTree("ambiguous_register")
        return from_step(previous[0])

    def from_step(i):
        if i in used:
            raise NotTree("shared_register_requires_graph")
        used.add(i)
        op,l,r=program[i]
        if op not in (0,1,2,3): raise NotTree("not_binary_arithmetic")
        return ("operator",op,from_slots(l,i),from_slots(r,i))

    if not program: raise NotTree("empty_program")
    root=from_step(len(program)-1)
    if len(used)!=len(program):
        raise NotTree("unused_steps")
    return root


def tree_depth(tree):
    return 0 if tree[0]=="number" else 1+max(tree_depth(tree[2]),tree_depth(tree[3]))


def catalog(gsm,splits=("train","held")):
    _,_,d,ids=prepare(gsm,include_source_ids=True)
    examples=read(gsm,"train")
    train=set(ids["word"]["train"])
    held=set(ids["word"]["held"])
    if train.intersection(held): raise ValueError("source overlap")
    out={};items={}
    for split in splits:
        good={}
        rejected=Counter()
        length=Counter()
        depths=Counter()
        roots=Counter()
        changed=Counter()
        for i,(_,positions,prog) in zip(ids["word"][split],d["word"][split],strict=True):
            try:
                if not 2<=len(prog)<=8:
                    raise NotTree("out_of_multistep_scope")
                if not 2<=len(positions)<=MENTIONS:
                    raise NotTree("input_scope")
                t=to_tree(prog,len(positions))
                row=examples[i]
                nums=[x for _,x in mentions(row["question"],words=True)]
                if len(nums)!=len(positions) or any(x.denominator!=1 or not 0<=x<10**8 for x in nums):
                    raise NotTree("input_scope")
                _,trace=annotation(row["question"],row["answer"],word_numbers=True)
                if any(x.result.denominator!=1 or not 0<=x.result<10**8 for x in trace):
                    raise NotTree("intermediate_scope")
                for j,(op,_,r) in enumerate(prog):
                    if op==3:
                        denom=next(iter(r))
                        div=nums[denom] if denom<CORE else trace[denom-CORE].result
                        if not 1<=div<=100:
                            raise NotTree("division_scope")
            except NotTree as ex:
                rejected[ex.args[0]]+=1
                continue
            good[i]=t
            length[len(prog)]+=1
            depths[tree_depth(t)]+=1
            roots[t[1]]+=1
            changed[len(prog)]+=int(t[1]!=prog[0][0])
        items[split]=[(i,examples[i]["question"],examples[i]["answer"],t) for i,t in good.items()]
        out[split]=dict(all_rows=len(ids["word"][split]),eligible=len(good),exclude=dict(rejected),
                        operations_hist=length,depth_hist=depths,root_operation_hist=roots,
                        root_differs_from_first_by_ops=changed,
                        checked_tree_ids_sha256=sha256(json.dumps(list(good),separators=(",",":")).encode()).hexdigest(),
                        checked_tree_targets_sha256=sha256(json.dumps(good,separators=(",",":")).encode()).hexdigest())
    return items,out


def run(a):
    wall,cpu=perf_counter(),process_time()
    _,out=catalog(a.gsm)
    return dict(rows=out,source_train_sha256=sha256((a.gsm/"train.jsonl").read_bytes()).hexdigest(),
                wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gsm",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
