"""Held-only new wording. Never use these rows to train or select weights."""
import argparse
import hashlib
import itertools
import json
import random
import re
from pathlib import Path

from generate import FAMILIES, INDEX, label

BODY=(
 "Ari's collection grew by {b} cards from a starting count of {a}. Bo's collection shrank by {d} cards from a starting count of {c}.",
 "Ari was charged {b} dollars for every one of {a} tickets; Bo was charged {d} dollars for every one of {c} tickets.",
 "The packing slip records {a} sealed boxes containing {b} items apiece and {c} items still outside the boxes.",
 "A fence encloses a rectangular garden whose adjacent edges measure {a} meters and {b} meters.",
)
ASK=(
 ("Report the resulting number of cards in Ari's collection.","Report the resulting number of cards in Bo's collection."),
 ("How many dollars did Ari's entire ticket purchase come to?","How many dollars did Bo's entire ticket purchase come to?"),
 ("Count only the items already packed.","Count all the items, whether packed or not."),
 ("How many square meters would cover the entire interior of the fence?","How many meters is one complete trip around the fence?"),
)
NEW_ORDER=((1,0,3,2),(1,0,3,2),(0,1,2),(0,1))


def scene(f,n):
    n=tuple(n)
    return f,tuple(sorted(n[:2])) if f==3 else n[:3] if f==2 else n


def prior_scenes(paths):
    result=set()
    for p in paths:
        with p.open() as stream:
            for line in stream:
                r=json.loads(line);f=FAMILIES.index(r["family"])
                order=INDEX[f][r["body_style"]]
                vals=list(map(int,re.findall(r"\d+",r["queries"][0]["question"])))
                if len(vals)!=len(order):
                    raise ValueError("unexpected original numeric slots")
                canonical=dict(zip(order,vals,strict=True))
                result.add(scene(f,[canonical[i] for i in range(len(order))]))
    return result


def verify(f,story,n,answer):
    found=tuple(map(int,re.findall(r"\d+",story)))
    order=NEW_ORDER[f]
    if found!=tuple(n[i] for i in order):
        raise ValueError("wrong surface operands")
    v=dict(zip(order,found,strict=True));a,b=v[0],v[1]
    if f==0:
        check=(len(range(-b,a)),len(range(v[3],v[2])))
    elif f==1:
        check=(sum(itertools.repeat(a,b)),sum(itertools.repeat(v[2],v[3])))
    elif f==2:
        packed=sum(itertools.repeat(a,b));check=(packed,packed+v[2])
    else:
        check=(sum(itertools.repeat(a,b)),sum((a,b,a,b)))
    if check!=answer or answer[0]==answer[1] or min(answer)<=0:
        raise ValueError("wrong answer pair")


def generate(n,old):
    rng=random.Random(925901)
    seen=set(old)
    out=[]
    for f,family in enumerate(FAMILIES):
        i=0
        while i<n:
            values=tuple(rng.randint(2,140) for _ in range(4))
            key=scene(f,values)
            if key in seen or (f==0 and values[2]<=values[3]):
                continue
            ans=label(f,*values)
            if ans[0]==ans[1]:
                continue
            story=BODY[f].format(**dict(zip("abcd",values,strict=True)))
            verify(f,story,values,ans)
            seen.add(key)
            order=(0,1) if i%2==0 else (1,0)
            p=[dict(question=story+" "+ASK[f][j],answer="#### "+str(ans[j])) for j in order]
            out.append(dict(family=family,body_style=3,question_style=3,queries=p))
            i+=1
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--exclude",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path)
    p.add_argument("--pairs-per-family",type=int,default=100)
    a=p.parse_args()
    if not 1<=a.pairs_per_family<=120:
        p.error("pairs-per-family must be in [1, 120]")
    old=prior_scenes(a.exclude)
    rows=generate(a.pairs_per_family,old)
    raw="".join(json.dumps(r,separators=(",",":"))+"\n" for r in rows).encode()
    if a.out:
        with a.out.open("xb") as stream:
            stream.write(raw)
    print(json.dumps(dict(pairs=len(rows),questions=2*len(rows),seed=925901,pairs_per_family=a.pairs_per_family,
                          excluded_prior_scenes=len(old),sha256=hashlib.sha256(raw).hexdigest()),sort_keys=True))
