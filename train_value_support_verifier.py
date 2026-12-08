"""Train a matched same-value hard-negative intervention; evaluate sealed out-of-family sets."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_system_width import stack
from audit_value_swap import accepted
from learned_arithmetic_chain import save
from portable_optimizer import public_model
from null_value_pointer import NullPointer,predictions
from value_support_verifier import Support,features,to_candidates
from value_support_data import Rect,sample,vocabulary


ROLES=("count","left_price","right_price","receipt")
STEPS=420
BATCH=9


def document_hash(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def seal_groups():
    v=vocabulary()
    d={f:[u for i in range(64) for u in sample(72841,i,f)] for f in ("dev","structure","cue")}
    fit=[u for i in range(16) for u in sample(2616,i,"train")]
    families={f:{r.text for r in a} for f,a in dict(d,fit=fit).items()}
    for i,(f,a) in enumerate(families.items()):
        if any(a & families[g] for g in list(families)[:i]):raise ValueError("split overlap")
    for p in (*d.values(),fit):
        for row in p:
            a=features(row.text,row.names,v)
            n=to_candidates(row.rows,a[-1])
            if row.gold:
                if row.rows.count(row.gold)!=1 or len(n)!=16 or any(tuple(a[-2][k] for k in c)!=row.values for c in n):
                    raise ValueError("not a same-value full factorial")
                if sum(a[1])<2:raise ValueError("empty query")
    h={f:document_hash([r.__dict__ for r in a]) for f,a in d.items()}
    return v,d,h


def training(seed,step,v):
    raw=[sample(seed,step*(BATCH//3)+i,"train") for i in range(BATCH//3)]
    rows=[];hard=[];truth=[]
    for a,b,bad in raw:
        trio=(a,b,bad)
        for j,r in enumerate(trio):
            rows.append(r);truth.append(r.rows.index(r.gold) if r.gold is not None else -1)
            hard.append(r.rows.index(trio[1-j].gold) if j<2 else -1)
    ids=[];qs=[];z=np.full((len(rows),16,4),-1,dtype=np.int64)
    for i,r in enumerate(rows):
        x,q,_,_,sp=features(r.text,r.names,v)
        ids.append(x);qs.append(q)
        z[i,:len(r.rows)]=to_candidates(r.rows,sp)
    return [torch.as_tensor(np.asarray(q)) for q in (ids,qs,z,truth,hard)]


def scores(m,v,r,ablate_query=False):
    x,q,_,n,e=features(r.text,r.names,v)
    lattice=to_candidates(r.rows,e)
    if ablate_query:
        x=x.copy()
        x[q.astype(bool)]=1
    if not len(lattice):return None,None,None
    z=m(*(torch.as_tensor(a[None]) for a in (x,q,lattice)))[0].numpy()
    i=int(z.argmax());return float(z[i]),r.rows[i],tuple(n[j] for j in lattice[i])


def threshold(dev,budget=.05):
    """Maximize jointly correct positive coverage under fixed negative budget."""
    valid=[a for r,a in dev if r.gold is not None]
    bad=[a for r,a in dev if r.gold is None]
    levels=sorted({a[0] for a in valid+bad if a[0] is not None})
    levels.append(max(levels,default=0)+1)
    def objective(t):
        false=sum(s is not None and s>=t for s,_,_ in bad)
        if false>len(bad)*budget:return (-1,-1,0)
        correct=sum(s is not None and s>=t and p==r.gold for r,(s,p,_) in dev if r.gold)
        accepted=sum(s is not None and s>=t for s,_,_ in valid)
        return (correct,-(accepted-correct),t)
    return max(levels,key=objective)


def external(raw,v):
    d=json.loads(raw)
    if [k["id"] for k in d]!=[f"RV{i:02}" for i in range(1,17)]:raise ValueError("original panel IDs")
    out=[]
    for r in d:
        text=r["question"];names=tuple(r["anchors"]); counts=r["expected"]["counts"]
        _,_,types,n,sp=features(text,names,v)
        c=[k for k in n if types[k]==1];w=[k for k in n if types[k]==2]
        if len(c)*len(w)**3>4096:raise ValueError("too many external proposals")
        comb=[tuple(sp[q] for q in ((i,)+j)) for i,j in product(c,permutations(w,3))]
        gold=[];vals=[]
        if counts is not None:
            for j,role in enumerate(ROLES):
                k,phrase=r["source"][role]
                if text.count(phrase)!=1:raise ValueError("ambiguous source phrase")
                ix=text.index(phrase)
                zz=[s for t,s in sp.items() if n[t]==k and types[t]==(1 if j==0 else 2) and
                    ix<=s[0] and s[1]<=ix+len(phrase)]
                if len(zz)!=1:raise ValueError((r["id"],role,zz))
                gold+=zz;vals.append(k)
            cc,x,y,b=vals
            if x==y or y-x==0:raise ValueError("nonunique key")
            right=Fraction(b-cc*x,y-x);left=cc-right
            if [left,right]!=counts or left<0 or right<0:raise ValueError("wrong independent answer key")
            if tuple(gold) not in comb:raise ValueError("missing audit lattice span")
        out.append(Rect(text,names,tuple(comb),tuple(gold) if gold else None,tuple(vals) if vals else None,
                        tuple(counts) if counts is not None else None,"independent",r["id"]))
    return out


def evaluate(rows,proposals,t,core):
    stat=Counter(n=len(rows));notes=[];pairs=defaultdict(list)
    for r,(score,pp,val) in zip(rows,proposals):
        support=score is not None and score>=t
        ans=None
        if support:
            sol,_=accepted(val,core)
            if sol is not None:ans=tuple(sol)
        stat["coverage"]+=int(ans is not None)
        stat["support_pass"]+=int(support)
        if r.gold is None:
            stat["negative"]+=1
            stat["false_accept"]+=int(ans is not None)
        else:
            stat["positive"]+=1
            stat["lattice_coverage"]+=int(r.gold in r.rows)
            stat["top_span"]+=int(pp==r.gold)
            stat["span_pass"]+=int(support and pp==r.gold)
            ok=pp==r.gold and ans==r.answer
            stat["joint"]+=int(ok)
            stat["answer_exact"]+=int(ans==r.answer)
            stat["wrong_source_right_answer"]+=int(ans==r.answer and pp!=r.gold)
            stat["wrong_answer"]+=int(ans is not None and ans!=r.answer)
            pairs[r.pair].append(bool(ok))
        notes.append(dict(id=r.pair,candidates=len(r.rows),score=score,support=bool(support),
                          top_spans=pp,answer=ans,span_equal=(pp==r.gold if r.gold else None)))
    both=[x for x in pairs.values() if len(x)==2]
    stat["pairs"]=len(both);stat["both_joint"]=sum(all(x) for x in both)
    return dict(counts=dict(stat),notes=notes)


@torch.inference_mode()
def frozen_guess(r,v,m,swap=False):
    def run(names):
        x,q,u,n,e=features(r.text,names,v)
        p,g,a=m(torch.tensor(x[None]));z=predictions(p[0],g[0],a[0],torch.as_tensor(u),n,True)
        if z is None:return None
        vals,idx=z
        score=float(torch.softmax(g[0],0)[1])
        return score,tuple(e[j] for j in idx),vals
    a=run(r.names)
    if a is None:return None,None,None
    if swap:
        b=run(r.names[::-1])
        if b is None or a[1]!=(b[1][0],b[1][2],b[1][1],b[1][3]):return None,None,None
    return a


def train(a,d,h,v):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);torch.manual_seed(a.seed)
    m=Support(len(v));o=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,arm=a.arm,seed=a.seed,steps=STEPS,vocab=v,
             splits=h,param_count=sum(q.numel() for q in m.parameters()),
             data_sha256=sha256(Path("value_support_data.py").read_bytes()).hexdigest(),
             arch_sha256=sha256(Path("value_support_verifier.py").read_bytes()).hexdigest(),
             training_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt"
    step=0;hist=[]
    if a.resume:
        s=torch.load(cp,weights_only=True,map_location="cpu")
        if s["contract"]!=cfg or not 0<s["step"]<=STEPS:raise ValueError("resume contract")
        m.load_state_dict(s["model"]);o.load_state_dict(s["optimizer"])
        hist=s["history"];step=s["step"]
    elif cp.exists():raise FileExistsError(cp)
    t=perf_counter();t_cpu=process_time()
    for j in range(step+1,STEPS+1):
        x,q,z,y,hard=training(a.seed,j,v);p=m(x,q,z);ix=torch.arange(len(y))
        positive=y.ge(0);refer=p[ix,y.clamp(min=0)]
        neg=(~z[...,0].lt(0));neg[ix[positive],y[positive]]=False
        stable=F.softplus(-refer[positive]).mean()+.70*F.softplus(p[neg]).mean()
        # Same fits, one additional preference between two individually
        # plausible equal-valued rows for opposite goals in the same story.
        rank=F.softplus(1.-refer[positive]+p[ix[positive],hard[positive]]).mean()
        loss=stable+(.8 if a.arm=="contrast" else 0.)*rank
        o.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
        if j%70==0:
            hist.append(dict(step=j,loss=float(loss.detach()),rank=float(rank.detach())))
            save(cp,dict(step=j,contract=cfg,model=m.state_dict(),optimizer=o.state_dict(),history=hist))
            print(json.dumps(hist[-1]),flush=True)
    fit_seconds=perf_counter()-t
    w=a.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(w)
    with torch.inference_mode():
        m.eval();core=stack(a.seed,a.stack)
        dev=list(zip(d["dev"],[scores(m,v,r) for r in d["dev"]]))
        th=threshold(dev)
        results={k:evaluate(rs,[scores(m,v,r) for r in rs],th,core) for k,rs in d.items()}
        for k in ("structure","cue"):
            ss=[scores(m,v,r,ablate_query=True)[1] for r in d[k]]
            results[k]["query_words_removed_top_span"]=sum(r.gold==s for r,s in zip(d[k],ss) if r.gold)
    output=dict(config=cfg,history=hist,results=results,threshold=th,fit_seconds=fit_seconds,
                cpu_seconds=process_time()-t_cpu,wall_seconds=perf_counter()-t,weights_sha256=sha256(w.read_bytes()).hexdigest())
    atom(a.out/"result.json",output)
    print(json.dumps({k:d["counts"] for k,d in results.items()}))


def atom(path,out):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(path)


@torch.inference_mode()
def independent(a,d,v):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);t=process_time()
    raw=a.fixture.read_bytes();rows=external(raw,v);core=stack(a.seed,a.stack)
    rs={};record={}
    for mode,w in (("ordinary",a.ordinary),("contrast",a.contrast)):
        st,k=public_model(w);amount=json.loads((w.parent/"result.json").read_text())
        if (k["seed"],k["arm"],k["vocab"])!=(a.seed,mode,v) or amount["config"]!=k:raise ValueError("fit mismatch")
        m=Support(len(v)).eval();m.load_state_dict(st);tune=amount["threshold"]
        rs[mode]=evaluate(rows,[scores(m,v,r) for r in rows],tune,core)
        record[mode]=dict(weights_sha256=sha256(w.read_bytes()).hexdigest(),dev_threshold=tune)
    st,k=public_model(a.baseline);b=NullPointer(len(k["vocab"])).eval();b.load_state_dict(st)
    if k["seed"]!=a.seed or k["arm"]!="diverse":raise ValueError("baseline mismatch")
    for mode,swap in (("frozen_confidence",False),("frozen_anchor_agreement",True)):
        q=[frozen_guess(r,k["vocab"],b,swap) for r in rows]
        rs[mode]=evaluate(rows,q,.5,core)
        # Compare at the same attempted-coverage count without labels. This
        # diagnostic may differ in arithmetic acceptance and is not a deployable threshold.
        for m in ("contrast","ordinary"):
            n=rs[m]["counts"].get("support_pass",0)
            avail=sorted(((-s,i) for i,(s,_,_) in enumerate(q) if s is not None))[:n]
            ix={i for _,i in avail}
            rs[f"{mode}_match_{m}"]=evaluate(rows,[j if i in ix else (None,None,None)
                for i,j in enumerate(q)],.5,core)
    h=dict(fixture_sha256=sha256(raw).hexdigest(),gold_sha256=document_hash([r.gold for r in rows]))
    out=dict(seal=h,seed=a.seed,fits=record,results=rs,cpu_seconds=process_time()-t)
    atom(a.out,out)
    print(json.dumps({k:d["counts"] for k,d in rs.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--arm",choices=("ordinary","contrast"));p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    for k in ("out","fixture","ordinary","contrast","baseline"):
        p.add_argument("--"+k,type=Path)
    p.add_argument("--seal",action="store_true");p.add_argument("--resume",action="store_true");a=p.parse_args()
    v,d,h=seal_groups()
    if a.seal:
        ext=external(a.fixture.read_bytes(),v) if a.fixture else []
        print(json.dumps(dict(generated=h,independent_rows=len(ext),
            independent_gold=document_hash([r.gold for r in ext]))))
    elif a.fixture:
        if any(q is None for q in (a.seed,a.out,a.ordinary,a.contrast,a.baseline)):p.error("missing independent arguments")
        independent(a,d,v)
    elif any(q is None for q in (a.seed,a.arm,a.out)):p.error("missing fit arguments")
    else:train(a,d,h,v)
