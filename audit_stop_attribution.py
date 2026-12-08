"""Separate genuine greedy STOP errors from earlier action/reference differences."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_rollout_error_position import matches
from audit_typed_quantities import score_plan
from learned_trace_planner import LIMIT
from neural_first_branch import pack
from train_constant_planner import batch, prepare


def first_departure(trace, gold):
    """Assign one case using only the longest reference-equivalent prefix."""
    if not 0 < len(gold) < len(trace):
        raise ValueError("reference must fit with space for terminal STOP")
    for index, (step, want) in enumerate(zip(trace, gold)):
        if step[0] == 4:
            return index, "early_stop_after_prefix" if index else "early_stop_at_start"
        if not matches(step, want):
            if step[0] != want[0]:
                return index, "wrong_operator"
            return index, "wrong_operands"
    return len(gold), "exact_stop" if trace[len(gold)][0] == 4 else "overrun_after_complete"


def summary(scores):
    arr = np.asarray(scores)
    return dict(rows=len(arr), quartiles=np.quantile(arr, [.25,.5,.75]).tolist()
                if len(arr) else None)


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    wall,cpu=perf_counter(),process_time()
    vocab, constants, data, ids=prepare(a.gsm,include_source_ids=True)
    held=data["enhanced"]["held"]
    rows=ids["enhanced"]["held"]
    if set(rows).intersection(ids["enhanced"]["train"]):
        raise ValueError("held source leaked into fit")
    results=[]
    for weights in a.weights:
        net, words, config=load_checkpoint(weights)
        if words[:len(vocab)]!=vocab or config["arm"]!="enhanced":
            raise ValueError("checkpoint is not compatible with the fixed held encoding")
        net.eval()
        counts=Counter({k:0 for k in ("early_stop_after_prefix","early_stop_at_start",
                     "wrong_operator","wrong_operands","exact_stop","overrun_after_complete")})
        length=defaultdict(Counter)
        prefix=Counter()
        terminal, nonterminal=[],[]
        reference_count=0
        for i in range(0,len(held),64):
            chunk=held[i:i+64]
            x,p,m,o,l,r=batch(chunk,np.arange(len(chunk)))
            pred=net(x,p,m,LIMIT)
            reference_count+=int(score_plan(pred,(o,l,r))[0].sum())
            scores=pred[0][...,4]-pred[0][...,:4].amax(-1)
            for j,(trace,(_,_,gold)) in enumerate(zip(pack(*pred),chunk,strict=True)):
                index, reason=first_departure(trace,gold)
                counts[reason]+=1
                length[len(gold)][reason]+=1
                for k in range(index+1):
                    prefix[k]+=1
                # The sample before a reference-aligned step is observed even
                # when its action is the first departure. Never use post-STOP logits.
                nonterminal.extend(scores[j,:min(index+1,len(gold))].tolist())
                if index==len(gold):
                    terminal.append(float(scores[j,index]))
        if sum(counts.values())!=len(held) or counts["exact_stop"]!=reference_count:
            raise ValueError("departure audit disagrees with reference plan counter")
        results.append(dict(seed=config["seed"],weights=weights.name,
                            weights_sha256=sha256(weights.read_bytes()).hexdigest(),
                            rows=len(held),counts=dict(counts),
                            reference_prefix_survival=dict(sorted(prefix.items())),
                            by_reference_length={k:dict(v) for k,v in sorted(length.items())},
                            stop_margin=dict(reached_reference_end=summary(terminal),
                                             reached_nonterminal_states=summary(nonterminal))))
    return dict(held_ids_sha256=sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest(),
                results=results,wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gsm",type=Path,required=True)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("weights",nargs="+",type=Path)
    print(json.dumps(run(parser.parse_args()),indent=2,allow_nan=False))
