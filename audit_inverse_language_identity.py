"""Retrospective diagnostic: does preserving unknown word identity change scores?"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import process_time

import torch

from inverse_language_experiment import candidate_matches,candidates,pack,signature
from train_value_support_verifier import atom
from vm_inverse_language_ranker import TOKEN,encode_row,load_ranker,rank_row


NEUTRAL=("amber","maple","slate","copper","silver","cedar","stone","paper","blue","ivory","gray","jade","umber","violet")


def remap(row,vocab,mode):
    text=row["text"]; known=set(vocab); aliases=[t for t in NEUTRAL if t in known]
    if len(aliases)<3:raise ValueError("trained vocabulary lacks neutral identities")
    protected=[q for c in row["candidates"] if "spans" in c for q in c["spans"]]
    tokens=[m for m in TOKEN.finditer(text) if m.group().isascii() and m.group().isalpha()
            and m.group().lower() not in known and all(
                m.start()>=end or m.end()<=start for start,end in protected)]
    names={x:i for i,x in enumerate(dict.fromkeys(m.group().lower() for m in tokens))}
    values=[aliases[names[m.group().lower()]%len(aliases)] for m in tokens]
    if mode=="occurrence_shuffled":
        Random(int.from_bytes(sha256(text.encode()).digest()[:8],"big")).shuffle(values)
    elif mode!="identity":raise ValueError("unknown alias mode")
    boundaries={0,len(text),*row["target_span"],*(q for span in protected for q in span)}
    def pos(i):
        return i+sum(len(new)-(t.end()-t.start()) for t,new in zip(tokens,values,strict=True) if t.end()<=i)
    moved={i:pos(i) for i in boundaries}
    pieces=[];k=0
    for tok,new in zip(tokens,values,strict=True):
        pieces+=[text[k:tok.start()],new];k=tok.end()
    pieces.append(text[k:])
    changed=dict(text="".join(pieces),target_span=[moved[x] for x in row["target_span"]],
                 candidates=[dict(c,spans=[[moved[z] for z in sp] for sp in c["spans"]])
                    if "spans" in c else c for c in row["candidates"]])
    return changed,len(tokens),len(names)


def audit(a):
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    data=json.loads(a.fixture.read_bytes());net,vocab,cfg=load_ranker(a.weights)
    start=process_time();obs=[];per=defaultdict(Counter);groups=defaultdict(lambda:defaultdict(list));encoded=defaultdict(dict)
    for x in data:
        raw=candidates(x,True)
        if not raw["candidates"]:raise ValueError("diagnostic requires all parent competitors")
        packed=pack(x,raw,abstain=True)
        obs0={};valid=x["status"]=="unique"
        target=signature(x["equation"]) if valid else None
        for m in ("original","identity","occurrence_shuffled"):
            d,u,k=(packed,0,0) if m=="original" else remap(packed,vocab,m)
            encoded[m].setdefault(x["parent"],[]).append(encode_row(d,vocab)[:3])
            q=rank_row(net,vocab,d)
            idx=max(range(len(q)),key=q.__getitem__)
            refused=idx==len(q)-1
            matched=(valid and not refused and candidate_matches(x,raw,raw["candidates"][idx],target))
            accepted_invalid=not valid and not refused
            ok=(matched if valid else refused)
            per[m].update(n=1,answerable=int(valid),positive_exact=int(matched),bad_control=int(accepted_invalid),
                          positive_abstain=int(valid and refused),aliases=u,alias_types=k)
            groups[m][x["parent"]].append(ok)
            obs0[m]=dict(accepted=not refused,match=bool(matched),chosen=idx,aliases=u,alias_types=k)
        obs.append(dict(id=x["id"],parent=x["parent"],valid=valid,result=obs0))
    both={m:sum(len(xs)==2 and all(xs) for xs in mm.values()) for m,mm in groups.items()}
    collision={m:sum(len(xs)==2 and xs[0]==xs[1] for xs in mm.values()) for m,mm in encoded.items()}
    o=dict(seed=cfg["seed"],arm=cfg["arm"],results=per,contrasts=both,encoded_pair_collisions=collision,
           details=obs,cpu_seconds=process_time()-start)
    atom(a.out,o);print(json.dumps({k:v for k,v in o.items() if k!="details"}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threads",type=int,default=1)
    for k in ("fixture","weights","out"):p.add_argument("--"+k,type=Path,required=True)
    audit(p.parse_args())
