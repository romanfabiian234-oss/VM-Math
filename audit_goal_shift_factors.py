"""Factorial diagnostic for new names vs paraphrases of paired questions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import torch

from audit_constant_planner_external import load_checkpoint
from learned_gsm_baseline import tokens
from neural_contrast_corpus import pairs
from train_goal_swap import diagnose


def key(record):
    return " ".join(tokens(record["question"]))


def run(weights):
    objs=[load_checkpoint(p) for p in weights]
    vocab=objs[0][1]
    if any(v!=vocab for _,v,_ in objs):
        raise ValueError("different tokenizations")
    used=[]
    pairs(vocab,2800,True,4017,records=used)
    seen={key(r) for r in used}
    seen_raw=set()
    def panel(held_names,held_templates):
        records=[]
        raw=pairs(vocab,480,False,613923,records=records,
                  held_names=held_names,held_templates=held_templates)[0]
        compatible=[]
        overlaps=0
        for i,g in enumerate(raw):
            ks={key(r) for r in records[2*i:2*i+2]}
            if len(ks)!=2:
                raise ValueError("pair collapsed")
            if ks&seen:
                overlaps+=1
            else:
                compatible.append(g)
                seen_raw.update(ks)
        return compatible,overlaps
    rows={}
    start=time.perf_counter()
    for names in (False,True):
        for template in (False,True):
            data,excluded=panel(names,template)
            rows[f"names_{int(names)}_templates_{int(template)}"]=dict(
                excluded_training_overlap_pairs=excluded,
                models=[dict(sha=sha256(p.read_bytes()).hexdigest(),**diagnose(net,data))
                        for p,(net,_,_) in zip(weights,objs,strict=True)])
    return dict(controls="same new numbers and scenarios, vary names and paraphrases; no answer inference",
                question_keys=len(seen_raw),generated_seed=613923,results=rows,
                wall_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",type=Path,nargs="+")
    torch.set_num_threads(1)
    print(json.dumps(run(p.parse_args().weights),indent=2))
