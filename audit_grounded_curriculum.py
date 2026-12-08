"""Evaluate frozen planners on the same structural and contrast panels."""
import argparse
import json
from pathlib import Path

import torch

from audit_neural_plan_execution import load,run
from learned_trace_planner import split
from neural_contrast_corpus import pairs
from train_factor_planner import measure_pairs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("arithmetic",type=Path)
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--packed",type=Path,required=True)
    p.add_argument("--factor",type=Path,required=True)
    p.add_argument("--mix",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    v,*_=split(a.data)
    contrast,shapes=pairs(v,240,False,605733)
    out={}
    for tag,kind in (("legacy","legacy"),("packed","packed"),("factor","factor"),("mix","factor")):
        w=getattr(a,tag)
        f=load(w,kind,v)
        contrast_value=measure_pairs(f,contrast)
        execution=run(argparse.Namespace(data=a.data,weights=w,arithmetic=a.arithmetic,architecture=kind))
        out[tag]=dict(contrast=contrast_value,execution=execution)
    print(json.dumps(dict(contrast_families=shapes,models=out),indent=2))
