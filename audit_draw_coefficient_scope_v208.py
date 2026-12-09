"""Exact physical coefficient-provenance scope; no model tasks."""
import argparse
import ast
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile
from audit_draw_affine_scope_v207 import SHA,PREFIX,DEC,V,alignment,parse,solve
from audit_cogcomp_subtraction_v199 import norm,source_overlap,context,body_sig
from experiment_queue import atomic

def fingerprints(s):
    x=norm(s)
    b=body_sig(context(s)[0])
    return x,b

def collect(rows,selection,denied_full,denied_body):
    ids=Counter(r["iIndex"] for r in rows); cc=Counter(); sealed=[]; kept=[]; seen=set()
    for r in rows:
        oid=r["iIndex"]
        if selection is not None and oid not in selection:continue
        cc["seen"]+=1
        if ids[oid]!=1:cc["duplicate_source_id"]+=1;continue
        s=r["sQuestion"]; sig,b=fingerprints(s)
        if sig in denied_full or b in denied_body or sig in seen:
            cc["known_or_within_split_overlap"]+=1;continue
        try:
            vals=alignment(r)
            eqs=[parse(x) for x in r["Template"]]
            used={x.id for e in eqs for n in e for x in ast.walk(n) if isinstance(x,ast.Name)}-V
            if used!=set(vals):raise ValueError("coefficient count")
            result=sorted(solve(eqs,vals));gold=sorted(Fraction(x) for x in r["lSolutions"])
            if len(result)!=len(gold) or any(abs(x-y)>Fraction(1,100000000) for x,y in zip(result,gold)):
                raise ValueError("answer")
        except (ValueError,TypeError,KeyError,SyntaxError,ZeroDivisionError):
            cc["no_exact_replay_and_alignment"]+=1;continue
        sent=[x.split() for x in re.split(r"\s+[.!?]\s+",s.strip())]
        pos=[(i,j) for i,ss in enumerate(sent) for j,w in enumerate(ss) if DEC.fullmatch(w.replace(",",""))]
        good={(x["SentenceId"],x["TokenId"]) for x in r["Alignment"]}
        labels=tuple(int(x in good) for x in pos)
        if not len(good)==sum(labels) or not 3<=len(pos)<=12 or sum(labels)==len(labels):
            cc["no_valid_unused_candidate"]+=1;continue
        sig=norm(s);seen.add(sig)
        sealed.append((oid,sha256(sig.encode()).hexdigest(),labels))
        ctx=[tuple(w for w in ss) for ss in sent]
        kept.append((oid,ctx,pos,labels))
        cc["groups"]+=1;cc["candidates"]+=len(pos);cc["positive"]+=sum(labels)
        cc["not_prefix"]+=list(labels)!=sorted(labels,reverse=True)
        cc["not_suffix"]+=list(labels)!=sorted(labels)
    return kept,dict(counts=cc,seal=sha256(json.dumps(sealed).encode()).hexdigest())
def scope(a,*,include_rows=False):
    assert sha256(a.source.read_bytes()).hexdigest()==SHA
    with ZipFile(a.source) as z:
        base=json.loads(z.read(PREFIX+"draw.json"),parse_float=Decimal)
        train=set(map(int,z.read(PREFIX+"draw-train.txt").split()))
        target=json.loads(z.read(PREFIX+"dolphin_t2_final.json"),parse_float=Decimal)
    assert (len(base),len(train),len(target))==(1000,600,831)
    refbody,refq,hashes=source_overlap({k:getattr(a,k) for k in ("gsm_train","gsm_test","asdiv","svamp")})
    fit,f=collect(base,train,refq,refbody)
    before=[fingerprints(x["sQuestion"]) for x in base]
    ext,h=collect(target,None,refq|{x for x,_ in before},refbody|{b for _,b in before if b})
    receipt=dict(admitted=len(fit)>=50 and len(ext)>=35 and min(h["counts"]["not_prefix"],h["counts"]["not_suffix"])>=15,
                 fit=f,held=h,source_sha256=SHA,reference_checksums=hashes)
    return (receipt,fit,ext) if include_rows else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("source","gsm-train","gsm-test","asdiv","svamp","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",required=True,type=int,choices=(1,))
    a=p.parse_args();atomic(a.out,scope(a))
