"""Never-used matched source-scope stories with inversions and invalid controls."""
import argparse
from collections import Counter,defaultdict
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import torch

from audit_adaptive_system_width import stack
from null_value_pointer import NullPointer
from portable_optimizer import public_model
from train_value_scope_verifier import scores
from train_value_support_verifier import atom,evaluate,external,frozen_guess,document_hash
from value_scope_verifier import ScopeSupport
from value_support_data import vocabulary


def prepare(raw):
    d=json.loads(raw)
    if len(d)!=16 or len({r["id"] for r in d})!=16:raise ValueError("16 independent cases")
    # Reuse validation of the numeric lexical spans; the external adapter's
    # earlier fixture-specific IDs are not part of any predictor input.
    payload=json.dumps([dict(r,id=f"RV{i:02}") for i,r in enumerate(d,1)])
    rows=external(payload.encode(),vocabulary())
    out=[];p=defaultdict(list)
    for row,old in zip(rows,d):
        key=old.get("pair") if row.gold else None
        if row.gold and not key:raise ValueError("all positives must have a matched companion")
        row=replace(row,pair=key if key else old["id"])
        if key:p[key].append(row)
        out.append(row)
    if len(p)!=6 or any(len(i)!=2 for i in p.values()):raise ValueError("six matched pairs")
    for key,(a,b) in p.items():
        if a.names!=b.names or a.values!=b.values or a.answer!=b.answer or a.text==b.text or a.gold==b.gold:
            raise ValueError("not a matched numeric counterfactual "+str(key))
        if any(u==v for u,v in zip(a.gold,b.gold)):raise ValueError("all four sources should switch")
    return out,[r["id"] for r in d],dict(input=sha256(raw).hexdigest(),
         spans=document_hash([r.gold for r in out]),pairs=len(p),negative=4)


@torch.inference_mode()
def run(a,rows,ids,seal):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c=process_time();core=stack(a.seed,a.stack);v=vocabulary();rs={};record={}
    for mode,w in (("erased",a.erased),("aligned",a.aligned)):
        st,k=public_model(w);p=json.loads((w.parent/"result.json").read_text())
        if (k["seed"],k["mode"],k["vocab"])!=(a.seed,mode,v) or p["config"]!=k:raise ValueError("wrong state")
        m=ScopeSupport(len(v)).eval();m.load_state_dict(st);th=p["threshold"]
        rs[mode]=evaluate(rows,[scores(m,v,r,mode) for r in rows],th,core)
        record[mode]=dict(weights_sha256=sha256(w.read_bytes()).hexdigest(),threshold=th)
        if mode=="aligned":
            rs["aligned_lesion"]=evaluate(rows,[scores(m,v,r,"erased") for r in rows],th,core)
    st,k=public_model(a.baseline);m=NullPointer(len(k["vocab"])).eval();m.load_state_dict(st)
    if k["seed"]!=a.seed or k["arm"]!="diverse":raise ValueError("wrong frozen baseline")
    for name,swap in (("frozen_confidence",False),("frozen_dual_anchor",True)):
        rs[name]=evaluate(rows,[frozen_guess(r,k["vocab"],m,swap) for r in rows],.5,core)
    for view,v in rs.items():
        roles=Counter()
        for r,i,n in zip(rows,ids,v["notes"]):
            n["pair"]=n["id"];n["id"]=i
            s=n["top_spans"]
            if r.gold and s:
                for j,(x,y) in enumerate(zip(s,r.gold)):roles[j]+=int(x==y)
        v["unthresholded_exact_roles"]=[roles[j] for j in range(4)]
    res=dict(seed=a.seed,seal=seal,results=rs,weights=record,cpu_seconds=process_time()-c)
    atom(a.out,res)
    print(json.dumps({k:z["counts"] for k,z in rs.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True);p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--threads",type=int,default=1);p.add_argument("--seed",type=int,choices=(37,83))
    p.add_argument("--seal",action="store_true")
    for k in ("erased","aligned","baseline","out"):p.add_argument("--"+k,type=Path)
    a=p.parse_args();r,i,s=prepare(a.fixture.read_bytes())
    if a.seal:print(json.dumps(s))
    elif any(q is None for q in (a.seed,a.erased,a.aligned,a.baseline,a.out)):p.error("need seed, both verifier arms, frozen baseline and output")
    else:run(a,r,i,s)
