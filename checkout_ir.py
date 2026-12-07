"""Scoped compositional word-math experiment; not financial software."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from hashlib import blake2s,sha256
import itertools
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np
from train import atomic_npz

ROLES=("quantity","price","discount","tax","shipping","irrelevant")
# Domain: discount on items, then tax on discounted items, then delivery.
# Amounts are exact dollars; no real point-of-sale rounding is implied.
TARGETS={"subtotal":"subtotal","discount saving":"saving","final bill":"pay"}
COST={"quantity":"count","price":"money","discount":"rate","tax":"rate","shipping":"money","irrelevant":"count"}
D=512

# Per-role, lexically separated train/dev/test fragments. Ranker never sees a basket.
FRAGMENTS={
 "quantity":(("The order contains {n} units","The shopper buys {n} items","They purchased {n} pieces",
              "The parcel has {n} articles to sell","The customer takes {n} products"),
             ("They order {n} objects",),
             ("There are {n} mugs in the basket","The buyer selected {n} notebooks")),
 "price":(("Each unit costs ${n}","The per-item charge is ${n}","One unit is priced at ${n}",
           "The retailer charges ${n} for a single unit","Every piece has a price of ${n}"),
          ("Each article sells for ${n}",),
          ("The sticker on one mug reads ${n}","A single notebook carries a tag of ${n}")),
 "discount":(("A discount of {n}% is applied","A coupon takes off {n}%","The markdown is {n}%",
              "The merchant reduces the merchandise charge by {n}%","There is a reduction of {n}%"),
             ("Savings equal {n}% of the item cost",),
             ("They take {n}% off the merchandise","The coupon cuts the item charge by {n}%")),
 "tax":(("Sales tax is {n}%","Add {n}% in tax","The taxable charge has a {n}% levy",
         "The government charges tax at {n}%","There is a {n}% surcharge for tax"),
        ("Apply a sales levy of {n}%",),
        ("The receipt adds {n}% for the sales levy","The local tax rate is {n}%")),
 "shipping":(("Delivery costs ${n}","Shipping is ${n}","The carrier asks ${n}",
              "Postage is a flat ${n}","Add a ${n} delivery fee"),
             ("A fixed ${n} is due for mailing",),
             ("The courier charges ${n} to bring the parcel","A ${n} freight charge appears on the bill")),
 "irrelevant":(("The receipt identifier is {n}","The invoice number is {n}","This is order number {n}",
                "Use tracking code {n}","The batch identifier is {n}"),
               ("Reference code {n} is printed",),
               ("Order ID is {n}","The receipt is numbered {n}"))
}

NUMBER=re.compile(r"(?<![\w.])(?P<m>\$?)(?P<n>-?\d{1,6}(?:\.\d{1,2})?)(?P<p>%?)(?!\w|\.\d)")

@dataclass(frozen=True)
class Fact:
    index:int
    clause:str
    amount:Fraction
    unit:str

@dataclass(frozen=True)
class Sample:
    text:str
    gold:Fraction|None
    roles:tuple[str,...]|None
    group:str


def parse(text):
    if len(text)>750 or re.search(r"\d[,/]\d|\b(?:EUR|CAD|euros?)\b|€",text,re.I):
        return (),None
    parts=re.split(r"(?<=[.!?])\s+",text.strip())
    if len(parts)<3 or len(parts)>8:
        return (),None
    q=re.fullmatch(r"Find the (subtotal|discount saving|final bill)\?",parts[-1],re.I)
    if not q:
        return (),None
    facts=[]
    for i,clause in enumerate(parts[:-1]):
        hits=list(NUMBER.finditer(clause))
        if len(hits)!=1:
            return (),None
        h,=hits
        if h["m"] and h["p"] or re.search(r"\d",clause[:h.start()]+clause[h.end():]):
            return (),None
        unit="money" if h["m"] else "rate" if h["p"] else "count"
        facts.append(Fact(i,clause,Fraction(h["n"]),unit))
    return tuple(facts),TARGETS[q[1].lower()]


def allowed(role,fact):
    if COST[role]!=fact.unit or fact.amount<0:
        return False
    v=fact.amount
    if role=="quantity":
        return v.denominator==1 and 1<=v<=200
    if role=="irrelevant":
        return v.denominator==1 and bool(re.search(r"\b(?:id|identifier|code|numbered|number)\b",fact.clause.lower()))
    if role in ("discount","tax"):
        return v<=100
    return v<=100000


def execute(facts,roles,target):
    """Check role uniqueness, units and provenance before compiling a small DAG."""
    if not target or len(facts)!=len(roles) or len(set(roles))!=len(roles):
        return None
    if any(not allowed(role,f) for f,role in zip(facts,roles)):
        return None
    nodes={role:f.amount for f,role in zip(facts,roles)}
    if not {"quantity","price"}<=nodes.keys():
        return None
    base=nodes["quantity"]*nodes["price"]
    saving=base*nodes.get("discount",0)/100
    net=base-saving
    sales_tax=net*nodes.get("tax",0)/100
    values={"subtotal":base,"saving":saving,"pay":net+sales_tax+nodes.get("shipping",0)}
    return values[target]


def fallback(f):
    t=f.clause.lower()
    if f.unit=="count":
        order_ref=r"\b(?:id|identifier|code|numbered|order number|invoice number)\b"
        return "irrelevant" if re.search(order_ref,t) else "quantity"
    if f.unit=="money":
        return "shipping" if re.search(r"delivery|shipping|freight|postage|courier|carrier|mailing",t) else "price"
    if re.search(r"tax|levy",t):return "tax"
    if re.search(r"discount|coupon|markdown|takes? off|reduction|savings|reduces|cuts",t):return "discount"
    return "-"


def xfrag(text,ordered):
    s=NUMBER.sub(" NUM ",text.lower())
    ts=re.findall(r"[a-z]+",s)
    terms=[("w:"+x,1.) for x in ts]
    if ordered:
        terms += [("b:"+a+" "+b,.8) for a,b in zip(ts,ts[1:])]
        terms += [("c:"+w[i:i+3],.25) for w in ts for i in range(len(w)-2)]
    row=np.zeros(D,np.float32)
    for term,value in terms:
        h=int.from_bytes(blake2s(term.encode(),digest_size=4).digest(),"little")
        row[(h>>1)%D]+=value if h&1 else -value
    return row/max(1,float(np.linalg.norm(row)))


def fit(seed,ordered):
    rows=[(xfrag(t.format(n=11),ordered),i) for i,r in enumerate(ROLES) for t in FRAGMENTS[r][0]]
    x=np.stack([a for a,_ in rows]); y=np.array([b for _,b in rows])
    rng=np.random.default_rng(seed)
    w=rng.normal(0,.07,(x.shape[1],24)).astype("float32")
    u=rng.normal(0,.07,(24,len(ROLES))).astype("float32")
    for _ in range(450):
        ids=rng.integers(len(x),size=32); a=x[ids]; h=np.tanh(a@w)
        q=softmax(h@u); q[np.arange(len(ids)),y[ids]]-=1; q/=len(ids)
        gw=a.T@((q@u.T)*(1-h*h)); gu=h.T@q
        w-=.19*gw; u-=.19*gu
    return w,u


def softmax(z):
    g=np.exp(z-z.max(axis=-1,keepdims=True));return g/g.sum(axis=-1,keepdims=True)


def decode(facts,target,p,strategy,minp=0.,minmargin=0.):
    if not target or not facts:return None,None
    if strategy=="rules":
        r=tuple(fallback(f) for f in facts)
        if "-" in r:return None,None
        return execute(facts,r,target),r
    if strategy=="greedy":
        r=tuple(ROLES[int(i)] for i in p.argmax(1))
        return execute(facts,r,target),r
    best=[]
    for js in itertools.product(*(tuple(i for i,r in enumerate(ROLES) if allowed(r,f)) for f in facts)):
        roles=tuple(ROLES[i] for i in js)
        answer=execute(facts,roles,target)
        if answer is not None:
            vals=np.array([p[i,j] for i,j in enumerate(js)])
            best.append((float(np.log(np.maximum(vals,1e-20)).sum()),float(vals.min()),answer,roles))
    if not best:return None,None
    best.sort(reverse=True,key=lambda v:v[0])
    s,low,answer,r=best[0]
    if low<minp or len(best)>1 and s-best[1][0]<minmargin:return None,None
    return answer,r


def target_gold(values,target):
    # Independent closed form; benchmark inputs labelled before text generation.
    q,p,d,t,s=(values.get(k,0) for k in ROLES[:5])
    if target=="subtotal": return q*p
    if target=="saving":return q*p*d/100
    return q*p*(100-d)*(100+t)/10000+s


def panels(split):
    rng=random.Random({1:1907,2:7759}[split])
    combos=[("discount",),("tax","shipping"),("shipping","irrelevant")] if split==1 else [
        (),("discount","tax"),("discount","shipping","irrelevant"),("discount","tax","shipping","irrelevant"),("tax","irrelevant")]
    k=7 if split==1 else 11
    data=[]
    for opt in combos:
        for _ in range(k):
            names=list(("quantity","price",*opt));rng.shuffle(names)
            vs={r:Fraction(rng.randrange(1,24) if r=="quantity" else rng.randrange(1,55)) for r in names}
            if split==2:
                for r in ("price","shipping"):
                    if r in vs:vs[r]+=Fraction(rng.randrange(1,100),100)
            ss=[rng.choice(FRAGMENTS[r][split]).format(n=(f"{float(vs[r]):.2f}" if vs[r].denominator!=1 else str(vs[r]))) for r in names]
            for t,g in TARGETS.items():
                data.append(Sample(". ".join(ss)+f". Find the {t}?",target_gold(vs,g),tuple(names),",".join(opt)))
    neg=(
        "They buy 4 notebooks. Each costs $12. Each costs $9. Find the final bill?",
        "A shopper buys 3 items. A 10% discount applies. The coupon takes off 8%. Find the final bill?",
        "They order 4 mugs. The price is €15 each. Shipping is $3. Find the final bill?",
        "The buyer selects 4 notebooks. They cost $12 per unit. There is shipping and a discount. Find the final bill?",
        "They buy 3 items. The price is $12 per unit. Shipping is $5. Shipping is $9. Find the final bill?",
        "They buy 4 mugs. The price is $20 per unit. Import duty is 140%. Find the final bill?",
        "They buy 3 objects. The price is $12 per unit. The weight is 17 ounces. Find the final bill?"
    )
    offsets=(0,4) if split==1 else (4,7)
    data.extend(Sample(s,None,None,"broken-contract") for s in neg[offsets[0]:offsets[1]])
    return data


def assess(data,parsed,probs,strategy,minp=0.,margin=0.):
    ok=answers=false_accept=plan_hits=0
    err=[]
    for d,(facts,target),p in zip(data,parsed,probs,strict=True):
        a,r=decode(facts,target,p,strategy,minp,margin)
        answers+=a is not None
        ok+=a is not None and a==d.gold
        false_accept+=a is not None and d.gold is None
        plan_hits+=r is not None and r==d.roles and a is not None
        if a!=d.gold and len(err)<10:
            err.append({"group":d.group,"expected":str(d.gold),"answer":str(a),"pred_roles":r,"gold_roles":d.roles})
    return {"n":len(data),"correct":ok,"returned":answers,"false_accept":false_accept,
            "negative_count":sum(d.gold is None for d in data),"plan_hits":plan_hits,"fails":err}


def probabilities(rows,weights,ordered):
    w,u=weights
    return [softmax(np.tanh(np.stack([xfrag(f.clause,ordered) for f in fs])@w)@u)
            if fs else np.empty((0,len(ROLES))) for fs,_ in rows]


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--weights-dir",type=Path)
    a=cli.parse_args()
    dev,test=panels(1),panels(2)
    pd,pt=[[parse(d.text) for d in group] for group in (dev,test)]
    started=time.perf_counter()
    rules=assess(test,pt,[None]*len(test),"rules")
    rules["wall_s"]=time.perf_counter()-started
    out={"scaffolds_sha256":sha256(repr(FRAGMENTS).encode()).hexdigest(),
         "dev_n":len(dev),"test_n":len(test),"test_role_combinations":sorted({d.group for d in test}),
         "rules":rules,"runs":[]}
    for order in (False,True):
        for seed in (7,23,47):
            t,c=time.perf_counter(),time.process_time()
            w=fit(seed,order); train_wall=time.perf_counter()-t; train_cpu=time.process_time()-c
            pdev=probabilities(pd,w,order)
            grid=[]
            for p in (0.,.25,.45,.60,.75,.95,1.):
                for m in (0.,.4,1.):
                    r=assess(dev,pd,pdev,"constrained",p,m)
                    if r["false_accept"]==0:
                        grid.append((r["correct"],r["plan_hits"],-r["returned"],-p,-m,p,m))
            *_,p,m=max(grid)
            t=time.perf_counter()
            probs=probabilities(pt,w,order)
            selective=assess(test,pt,probs,"constrained",p,m)
            duration=time.perf_counter()-t
            r={"seed":seed,"ordered":order,"p":p,"margin":m,"train_cpu_s":train_cpu,"train_wall_s":train_wall,
               "selective_test_wall_s":duration,"greedy":assess(test,pt,probs,"greedy"),
               "constrained":assess(test,pt,probs,"constrained"),"selected":selective}
            out["runs"].append(r)
            if a.weights_dir:
                atomic_npz(a.weights_dir/f"checkout-{int(order)}-{seed}.npz",{"w":w[0],"u":w[1],
                    "meta":json.dumps({"schema":1,"seed":seed,"ordered":order,"minp":p,"margin":m,"roles":ROLES})})
            print(order,seed,[(r[v]["correct"],r[v]["returned"],r[v]["false_accept"]) for v in ("greedy","constrained","selected")],flush=True)
    out["peak_rss_mib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    a.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":main()
