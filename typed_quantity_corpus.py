"""Compile sealed text and training labels without exposing labels in normal inference."""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch

from experiments.typed_quantities.generate import DIMS,ROLES,dims_apply,OPS
from learned_gsm_baseline import Q,UNK,tokens
from learned_trace_planner import MENTIONS,LIMIT,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE

MANIFEST=Path(__file__).resolve().parent/"experiments/typed_quantities/manifest.json"


def get_records(root,split,manifest=MANIFEST):
    info=json.loads(manifest.read_text())[split]
    path=root/(split+".jsonl")
    if path.stat().st_size!=info["bytes"]:
        raise ValueError("typed split byte count changed")
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=info["sha256"]:
        raise ValueError("typed split content changed")
    rows=[json.loads(l) for l in raw.splitlines()]
    if len(rows)!=info["pairs"]:
        raise ValueError("typed split count changed")
    return rows,info["sha256"]


def validate_pair(pair):
    a,b=pair["variants"]
    if Counter(tokens(a["text"]))!=Counter(tokens(b["text"])) or a["answer"]==b["answer"]:
        raise ValueError("reciprocal contrast must keep word counts but change the answer")
    if a["plan"][0][0]!=2 or b["plan"][0][0]!=3:
        raise ValueError("reciprocal contrast has the wrong first action")
    return a,b


def prepare_row(r,lookup):
    q=r["text"]
    words=[Q,*[lookup.get(w,UNK) for w in tokens(q)]]
    ref=mentions(q,words=True)
    if len(ref)!=len(r["quantity_dimensions"]) or not 1<=len(ref)<=MENTIONS or len(words)>WORDS:
        raise ValueError("typed text exceeds ordinary VM-Math input contract")
    positions=[1+len(tokens(q[:span[0]])) for span,_ in ref]
    if len(set(positions))!=len(positions) or any(p>=len(words) for p in positions):
        raise ValueError("invalid numeric token provenance")
    n=len(ref)
    opplan=[]
    actual=[tuple(d) for d in r["quantity_dimensions"]]
    results=[tuple(d) for d in r["intermediate_dimensions"]]
    dimbank=list(actual)
    values=[num for _,num in ref]
    for k,(op,x,y) in enumerate(r["plan"]):
        if not 0<=x<n+k or not 0<=y<n+k:
            raise ValueError("out-of-order typed pointer")
        dim=dims_apply(op,dimbank[x],dimbank[y])
        if dim!=results[k]:
            raise ValueError("inconsistent known units")
        dimbank.append(dim)
        values.append(OPS[op](values[x],values[y]))
        opplan.append((op,(x if x<n else CORE+x-n,),(y if y<n else CORE+y-n,)))
    if (not 1<=len(opplan)<LIMIT or values[-1]!=Fraction(r["answer"])
            or any(len(d)!=len(DIMS) or any(type(j) is not int or abs(j)>2 for j in d) for d in dimbank)):
        raise ValueError("typed plan check failed")
    labels=(actual,[ROLES.index(z) for z in r["quantity_roles"]],
            results,[ROLES.index(z) for z in r["intermediate_roles"]])
    if len(labels[0])!=len(labels[1]) or len(labels[2])!=len(labels[3]):
        raise ValueError("incomplete typed annotations")
    return (words,positions,opplan),labels


def compile_pairs(records,vocab):
    lookup={w:i for i,w in enumerate(vocab)}
    return [prepare_row(r,lookup) for pair in records for r in validate_pair(pair)]


def as_tensors(labels,nsteps):
    rows=len(labels)
    a=np.zeros((rows,MENTIONS,len(DIMS)),dtype=np.int64)
    b=np.full((rows,MENTIONS),-100,dtype=np.int64)
    c=np.zeros((rows,nsteps,len(DIMS)),dtype=np.int64)
    d=np.full((rows,nsteps),-100,dtype=np.int64)
    for i,(dim,role,out,orole) in enumerate(labels):
        a[i,:len(dim)]=np.asarray(dim)+2
        b[i,:len(role)]=role
        c[i,:len(out)]=np.asarray(out)+2
        d[i,:len(orole)]=orole
    return tuple(torch.from_numpy(x) for x in (a,b,c,d))
