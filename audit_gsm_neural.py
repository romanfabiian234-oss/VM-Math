"""Score frozen weights on every official GSM8K test row, with trivial controls."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from learned_gsm_baseline import read,separate,score,Net


def num(x):
    if x is None:
        return None
    try:
        return Q(x)
    except (ValueError,ZeroDivisionError):
        return None


def run(a):
    train=read(a.data,"train")
    test=read(a.data,"test")
    target=[num(separate(r["answer"])[1]) for r in test]
    freq=Counter(num(separate(r["answer"])[1]) for r in train)
    before=freq.most_common(1)[0][0]
    controls={"train_modal_answer":{i:before for i in range(len(test))}}
    for label,ix in (("first_numeric_mention",0),("last_numeric_mention",-1)):
        pred={}
        for i,r in enumerate(test):
            vals=re.findall(r"-?\d[\d,]*(?:\.\d+)?",r["question"])
            pred[i]=num(vals[ix].replace(",","")) if vals else None
        controls[label]=pred
    scoring=np.random.default_rng(601977).permutation(len(test))[:320]
    selected=set(scoring.tolist())
    base={m:dict(all=sum(v[i] is not None and v[i]==x for i,x in enumerate(target)),
                 sample=sum(v[i] is not None and v[i]==target[i] for i in selected),
                 other=sum(v[i] is not None and v[i]==x for i,x in enumerate(target) if i not in selected))
          for m,v in controls.items()}
    out={}
    paired={}
    for weights in a.weights:
        begin=time.perf_counter()
        with np.load(weights,allow_pickle=False) as z:
            vocab=z["vocab"].tolist()
            meta=json.loads(str(z["metadata"]))
            m=Net(len(vocab),meta["width"])
            m.load_state_dict({k:torch.from_numpy(z[k].copy()) for k in z.files if k not in {"vocab","metadata"}})
        guess={}
        full=score(m,test,{w:i for i,w in enumerate(vocab)},vocab,full=True,outputs=guess,arm=meta["arm"])
        assert len(guess)==len(target)
        correct={i for i,v in guess.items() if v is not None and num(v)==target[i]}
        assert len(correct)==full["correct"]
        tag=meta["arm"]
        out[tag]=dict(all=full,sample=len(correct&selected),other=len(correct-selected),
                      eval_wall_seconds=time.perf_counter()-begin,weights_sha256=sha256(weights.read_bytes()).hexdigest())
        paired[tag]=correct
    return dict(full=len(test),fixed_sample=len(selected),remainder=len(test)-len(selected),
                simple_controls=base,models=out,
                jointly_correct={k:{l:len(a&b) for l,b in paired.items()} for k,a in paired.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    print(json.dumps(run(a),indent=2))
