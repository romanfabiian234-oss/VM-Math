"""Post-hoc frozen localization of refusal versus wrong grounding; never a runtime bypass."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import process_time

import torch

from audit_value_swap import prepare
from portable_optimizer import public_model
from value_word_binder import ValueBinder,encode,recover


@torch.inference_mode()
def audit(rows,m,v,mode):
    counts={}
    for alias in (False,True):
        c=Counter()
        for q in rows:
            try:x,u,a,e=encode(q["text"],q["entities"],v,aliases=alias)
            except ValueError:c["lexical_rejected"]+=1;continue
            p,g=m(torch.tensor(x[None]));c["eligible"]+=1;z=q["values"]
            if q["answer"] is not None:
                c["positive"]+=1;c["global_gate_declined_positive"]+=int(g[0].argmax()==0)
            z0=recover(p[0],torch.tensor([0.,1.]),torch.tensor(u),a,mode)
            if z0 is None:
                c["forced_gate_pointer_declined"]+=1;continue
            t,_=z0
            if q["answer"] is not None:
                c["forced_gate_exact_row"]+=int(tuple(z)==t)
                c["forced_gate_wrong_row"]+=int(tuple(z)!=t)
                c["forced_gate_count_exact"]+=int(t[0]==z[0])
                c["forced_gate_price_pair_exact"]+=int(t[1:3]==tuple(z[1:3]))
                c["forced_gate_receipt_exact"]+=int(t[3]==z[3])
            else:c["forced_gate_filled_incomplete_or_infeasible"]+=1
        counts[str(alias)]=c
    return counts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,default=1);p.add_argument("--inputs",type=Path,required=True)
    p.add_argument("--weights",type=Path,nargs=2,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    rows,h=prepare(a.inputs.read_bytes());r={}
    for q in a.weights:
        w,cfg=public_model(q)
        if cfg["seed"]!=a.seed:raise ValueError("checkpoint seed")
        m=ValueBinder(len(cfg["vocab"])).eval();m.load_state_dict(w)
        r[cfg["mode"]]=audit(rows,m,cfg["vocab"],cfg["mode"])
    assert r.keys()=={"tag","pointer"}
    out=dict(seed=a.seed,seal=h,results=r,cpu_seconds=process_time()-c)
    a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp");tmp.write_text(json.dumps(out,indent=2)+"\n");tmp.replace(a.out)
    print(json.dumps(out))
