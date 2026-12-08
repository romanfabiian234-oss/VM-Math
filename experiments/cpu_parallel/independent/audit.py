"""Independently verify cached branching using a hash-checked published model."""
from fractions import Fraction
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import resource
import sys
from time import perf_counter, process_time

import numpy as np
import torch

from audit_constant_planner_external import load_checkpoint
from audit_neural_plan_execution import arithmetic
from batched_neural_math import replay_all
from branch_fast_features import measured_proposals
from learned_division_selector import Ranker
from learned_gsm_baseline import read, separate
from neural_first_branch import CORE, encode_examples

HERE = Path(__file__).resolve().parent
CK = HERE / "pinned" / "checkpoints"
REV = "6c3d78649a5524c3018f20f2b88bed1de8e91fa9"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def panel():
    rows = []
    r = random.Random(725199)
    seen = set()
    for i in range(192):
        a, b, u, v = r.sample(range(2,49), 4)
        kind = i % 3
        if kind == 0:
            u, v = u % 5 + 1, v % 5 + 1
            facts = f"Mae has {a} red buttons and gets {u} more. Leo has {b} red buttons and gets {v} more."
            vals = a+u, b+v
            unit = "red buttons"
        elif kind == 1:
            a, b, u, v = a+50,b+50,u % 7+1,v % 7+1
            facts = f"Mae had {a} stamps and sent away {u} stamps. Leo had {b} stamps and sent away {v} stamps."
            vals = a-u, b-v
            unit = "stamps"
        else:
            a,b,u,v = a % 14 + 2,b % 14 + 2,u % 7 + 2,v % 7 + 2
            facts = f"Mae places {a} tiles in each of {u} bins. Leo places {b} tiles in each of {v} bins."
            vals = a*u,b*v
            unit = "tiles"
        if vals[0] == vals[1] or facts in seen:
            continue
        seen.add(facts)
        for name,n in zip(("Mae","Leo"),vals,strict=True):
            rows.append({"question":facts+f" How many {unit} does {name} have?", "gold":n})
    assert len(rows) % 2 == 0 and len(rows) > 340
    return rows


def heads(seed, model_path, arith_path):
    selector = CK / f"neural-first-branch-{seed}.npz"
    gate = CK / f"neural-first-branch-budget-{seed}.npz"
    with np.load(selector,allow_pickle=False) as z:
        s = json.loads(str(z["metadata"]))
        norm,w,b = (z["learned."+k].copy() for k in ("normalizer","weight","bias"))
    with np.load(gate,allow_pickle=False) as z:
        g = json.loads(str(z["metadata"]))
        mean,scale,coef,bias = (z[k].copy() for k in ("mean","scale","weight","bias"))
    assert s["seed"] == seed and s["base_sha256"] == digest(model_path) == g["base_sha256"]
    assert g["selector_sha256"] == digest(selector)
    ranking = Ranker()
    with np.load(CK/"neural-division-select37.npz",allow_pickle=False) as z:
        assert json.loads(str(z["metadata"]))["base_sha256"] == digest(arith_path)
        ranking.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    threshold = g["thresholds"]["25"]
    margin = np.log(s["selector_probability"]/(1-s["selector_probability"]))
    return ranking, lambda x: ((x-mean)/scale)@coef+bias>=threshold, lambda x: (x/norm)@w+b>margin


def run(seed, panels):
    wpath = CK / f"neural-triplet-reconciled{seed}-step2400.npz"
    planner,vocab,cfg = load_checkpoint(wpath)
    apath = CK / "neural-digit37-pairs.npz"
    core = arithmetic(apath)
    ranking,gate,choose = heads(seed,wpath,apath)
    constants = [Fraction(x) for x in cfg["constants"]]
    res = {}
    with torch.inference_mode():
        for key, records in panels.items():
            # No gold or reference plans are passed to any model or gate.
            packed, excluded = encode_examples([{"question":r["question"]} for r in records],vocab)
            g = [False]*len(records)
            h = [False]*len(records)
            yes = selected = changed_g = changed_a = changed_gate = changed_selection = 0
            cache = {}
            for i in range(0,len(packed),32):
                block = packed[i:i+32]
                inputs = [q[1] for q in block]
                sa = measured_proposals(planner,inputs,gate,shared=True)
                sb = measured_proposals(planner,inputs,gate,shared=False)
                ga,aa,fa,ya,_,ea = sa
                gb,ab,fb,yb,_,eb = sb
                ca = ea & choose(ya-fa)
                cb = eb & choose(yb-fb)
                changed_g += sum(a!=b for a,b in zip(ga,gb,strict=True))
                changed_a += sum(a!=b for a,b in zip(aa,ab,strict=True))
                changed_gate += int(np.count_nonzero(ea!=eb))
                changed_selection += int(np.count_nonzero(ca!=cb))
                yes += int(ea.sum())
                selected += int(ca.sum())
                elected = [a if c else p for a,c,p in zip(aa,ca,ga,strict=True)]
                values = [q[2] for q in block]
                for target,plans in ((g,ga),(h,elected)):
                    answers = replay_all(plans,values,constants,CORE,core,ranking,cache=cache)
                    for (status,y),(index,*_) in zip(answers,block,strict=True):
                        raw = records[index]["gold"]
                        target[index] = status=="finished" and raw is not None and y==Fraction(raw)
            res[key] = dict(rows=len(records), excluded=len(excluded), proposed=yes, switched=selected,
                            baseline=sum(g), selected_correct=sum(h),
                            gains=sum(b and not a for a,b in zip(g,h,strict=True)),
                            regressions=sum(a and not b for a,b in zip(g,h,strict=True)),
                            paired_both=None if key!="sealed_pairs" else [sum(x[j] and x[j+1] for j in range(0,len(x),2)) for x in (g,h)],
                            cached_greedy_changed=changed_g,cached_alternate_changed=changed_a,
                            cached_gate_changed=changed_gate,cached_choice_changed=changed_selection)
    return res


def main():
    out = Path(sys.argv[1])
    start,cpu = perf_counter(),process_time()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    data = Path(os.environ["VM_MATH_GSM8K"])
    rows=[]
    for r in read(data, "test"):
        try: n = str(Fraction(separate(r["answer"])[1]))
        except (ValueError, ZeroDivisionError): n = None
        rows.append({"question":r["question"],"gold":n})
    paired = panel()
    rows = rows[:32] if "--smoke" in sys.argv else rows
    paired = paired[:24] if "--smoke" in sys.argv else paired
    panels = {"gsm8k_verified":rows,"sealed_pairs":paired}
    quality = {"revision":REV,"panel_digests":{k:sha256(json.dumps(v,sort_keys=True).encode()).hexdigest() for k,v in panels.items()},
               "seeds":{str(s):run(s,panels) for s in (37,83)}}
    support=dict(quality=quality,resources=dict(cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-start,
                                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    line = json.dumps(support,sort_keys=True)
    tmp=out/"summary.json.tmp"
    tmp.write_text(line+"\n")
    tmp.replace(out/"summary.json")
    print(line)


if __name__=="__main__":
    main()
