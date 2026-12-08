"""Test role-lattice dependence and a fixed fusion with a separate learned proposal model."""
import argparse
from dataclasses import replace
from hashlib import sha256
from itertools import product,permutations
import json
from pathlib import Path
from time import process_time

import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from audit_value_scope_pairs import prepare
from null_value_pointer import NullPointer
from portable_optimizer import public_model
from train_value_support_verifier import atom, evaluate, external, seal_groups, threshold
from value_scope_verifier import ScopeSupport,scoped_features
from value_support_data import vocabulary
from value_support_verifier import features,to_candidates
from value_word_binder import pointer_mask

POLICIES=("scope","role","equal_weight_fusion")


def typed_lattice(r,v):
    _,_,u,n,e=features(r.text,r.names,v)
    counts=[j for j in n if u[j]==1];money=[j for j in n if u[j]==2]
    n0=len(counts)*len(money)*(len(money)-1)*(len(money)-2)
    if n0>4096:raise ValueError("typed candidates were not tested beyond 4096")
    combos=tuple(tuple(e[j] for j in (i,*p)) for i,p in product(counts,permutations(money,3)))
    return replace(r,rows=combos)


@torch.inference_mode()
def infer(r,scope,role,sv,rv):
    x,q,_,n,sp=scoped_features(r.text,r.names,sv,"aligned")
    xx,_,u,_,sp2=features(r.text,r.names,rv)
    if sp!=sp2:raise ValueError("token identities must refer to the same physical addresses")
    z=to_candidates(r.rows,sp)
    if len(z)==0:return {k:(None,None,None) for k in POLICIES}
    zz=torch.as_tensor(z[None]);s=scope(torch.as_tensor(x[None]),torch.as_tensor(q[None]),zz)[0]
    p,g,a=role(torch.as_tensor(xx[None]));mask=pointer_mask(torch.as_tensor(u[None]))[0]
    logit=p[0,:,:4].T.masked_fill(~mask,-1e4)
    lp=F.log_softmax(torch.cat((logit,a[0,:,None]),1),1)
    idx=torch.arange(4)[None]
    rr=lp[idx,zz[0]].mean(1)
    w=F.log_softmax(g[0],0)[1]
    # Ranking is the equal-support sum after per-story scale normalization.
    # Confidence uses the untouched absolute signals, not post-test tuning.
    scale=lambda h:(h-h.mean())/h.std(unbiased=False).clamp(min=.5)
    modes=dict(scope=(s,s),role=(rr,rr+w),equal_weight_fusion=(scale(s)+scale(rr),.25*s+rr+w))
    proposals={}
    for key,(rank,conf) in modes.items():
        i=int(rank.argmax());proposals[key]=(float(conf[i]), r.rows[i],tuple(n[j] for j in z[i]))
    return proposals


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
    v,d,h=seal_groups();sv=v
    raw=a.independent.read_bytes();orig=external(raw,v)
    raw2=a.pairs.read_bytes();paired,ids,seal=prepare(raw2)
    st,k=public_model(a.scope);model=ScopeSupport(len(sv)).eval();model.load_state_dict(st)
    if (k["seed"],k["mode"],k["vocab"])!=(a.seed,"aligned",sv):raise ValueError("scope mismatch")
    scope_default=json.loads((a.scope.parent/"result.json").read_text())["threshold"]
    st,b=public_model(a.role);rv=b["vocab"];role=NullPointer(len(rv)).eval();role.load_state_dict(st)
    if b["seed"]!=a.seed or b["arm"]!="diverse":raise ValueError("role mismatch")
    core=stack(a.seed,a.stack);calc=lambda rows:[infer(r,model,role,sv,rv) for r in rows]
    dev=[typed_lattice(r,v) for r in d["dev"]];q=calc(dev)
    cut={p:threshold(list(zip(dev,[x[p] for x in q]))) for p in POLICIES}
    sets=dict(dev=dev,ordinary_external_full=orig,paired_external_full=paired,typed_cue_full=[typed_lattice(r,v) for r in d["cue"]],
              role_restricted_cue=d["cue"])
    rs={}
    for name,rs0 in sets.items():
        pp=calc(rs0);rs[name]={}
        for mode in POLICIES:
            rs[name][mode]=evaluate(rs0,[p[mode] for p in pp],cut[mode],core)
        if name in ("typed_cue_full","role_restricted_cue"):
            rs[name]["scope_original_threshold"]=evaluate(rs0,[p["scope"] for p in pp],scope_default,core)
    atom(a.out,dict(seed=a.seed,cutoffs=cut,paired_seal=seal,dev_seal=h["dev"],cue_seal=h["cue"],
         independent_sha=sha256(raw).hexdigest(),weights={k:sha256(p.read_bytes()).hexdigest() for k,p in
         (("aligned",a.scope),("role",a.role))},results=rs,cpu_seconds=process_time()-c))
    print(json.dumps({f:{m:b["counts"] for m,b in p.items()} for f,p in rs.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83),required=True);p.add_argument("--threads",type=int,default=1)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("out","scope","role","independent","pairs"):p.add_argument("--"+k,type=Path,required=True)
    run(p.parse_args())
