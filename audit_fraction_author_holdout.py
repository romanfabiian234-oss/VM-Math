"""Audit routing + learned fraction backend on a separately transcribed author packet."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from discrete_rational_runtime import rational
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells
from train_discrete_rational import Local
from train_fraction_word_router import ADD,SUB,REJECT,Router,packed

NUMBER=re.compile(r"\b(?:\d+\s+\d+/\d+|\d+/\d+|\d+)\b")
OP={ADD:"add",SUB:"subtract",REJECT:"reject"}


def annotate(row):
    quantity_tokens=[]
    def number(m):
        i=len(quantity_tokens)
        quantity_tokens.append(m[0])
        return f"<q{i}>"
    def norm(v):
        v=NUMBER.sub(number,v)
        for i,name in enumerate(row["names"]):
            v=re.sub(r"\b"+re.escape(name)+r"\b",f"<{chr(97+i)}>",v,flags=re.I)
        return v
    return norm(row["story"])+" <break> "+norm(row["question"]),quantity_tokens


def numeric_encoding(s):
    # A format decoder only. Never sums/subtracts different source quantities.
    if " " not in s:
        return Fraction(s)
    a,b=s.split()
    return Fraction(a)+Fraction(b)


def bits(value,width):
    return np.asarray([[int(z) for z in f"{value:0{width}b}"]],dtype=np.uint8)


def generate(router,source,backend,packer=packed):
    quant=[annotate(x) for x in source]
    x,pos,n,*_=packer([(s,0,[0,1]) for s,_ in quant])  # Unused labels are dummy placeholders.
    with torch.inference_mode():
        k,r=router(x,pos,n)
    lab=k.argmax(1).tolist();role=r.argmax(2).tolist()
    out=[]
    for row,prep,tag,seat in zip(source,quant,lab,role):
        _,values=prep
        state="rejected";m=None
        if tag!=REJECT:
            if seat[0]==seat[1]:
                state="same_operand"
            else:
                a,b=(numeric_encoding(values[i]) for i in seat)
                n1,d1,n2,d2=a.numerator,a.denominator,b.numerator,b.denominator
                w=max(z.bit_length() for z in (n1,d1,n2,d2))
                if not 1<=w<=30:
                    state="width"
                else:
                    s,n,d,st,_=rational(*(bits(z,w) for z in (n1,d1,n2,d2)),np.asarray([tag==SUB],dtype=np.uint8),*backend)
                    state="ok" if st[0]==1 else "internal"
                    if state=="ok":
                        x,y=(int("".join(map(str,z[0])),2) for z in (n,d))
                        signed=("-" if s[0] else "")+str(x)
                        m=signed+("/"+str(y) if y!=1 else "")
        out.append(dict(id=row["id"],operation=OP[tag],roles=seat if tag!=REJECT else None,
                        result=m,status=state))
    return out


def score(output,keys):
    out=[];point=accepted=rejected=0
    for row in output:
        gold=keys[row["id"]]
        yes=gold["op"]!="reject"
        want=gold["op"]==row["operation"]
        role=False;match=False
        if yes:
            role=want and (row["roles"]==gold["roles"] or (gold["op"]=="add" and row["roles"]==gold["roles"][::-1]))
            match=role and row["status"]=="ok" and row["result"]==gold["result"]
            accepted+=int(match)
        else:
            match=want and row["status"]=="rejected"
            rejected+=int(match)
        point+=int(match)
        out.append(row|dict(correct=bool(match),correct_roles=bool(role),gold_op=gold["op"],source_group=gold["source_group"]))
    return dict(n=len(out),full=point,valid_correct=accepted,rejections_correct=rejected,cases=out)


def run(cfg):
    raw=cfg.inputs.read_bytes();keyraw=cfg.keys.read_bytes()
    if sha256(raw).hexdigest()!="09d6a2ea36a072a90294223c855bd906b2e66e5c57d28a9adfc00b68cca659a1":
        raise ValueError("input hash differs from sealed author packet")
    if sha256(keyraw).hexdigest()!="d8f8b1aef0e552bcd060890abf640bf91ae6460d210d5e240d0192a9034a8859":
        raise ValueError("review hash differs from sealed author packet")
    source=json.loads(raw);keys=json.loads(keyraw)
    by={}
    for p in cfg.routers:
        t,m=public_model(p);r=Router(m["arm"]).eval();r.load_state_dict(t)
        seed=m["seed"];cp=cfg.base
        k1=cp/f"neural-gcd-discrete-v1-{seed}-step600.npz"
        k2=cp/f"neural-division-fraction-v1-{seed}-step350.npz";k3=cp/f"neural-rational-algebra-v1-{seed}-step360.npz"
        b=Cells().eval();s,_=public_model(k1);b.load_state_dict(s)
        g=Gate().eval();s0,h0=public_model(k2);g.load_state_dict(s0)
        l=Local().eval();s1,h1=public_model(k3);l.load_state_dict(s1)
        if h1["gcd_weights_sha256"]!=sha256(k1.read_bytes()).hexdigest() or h1["division_gate_sha256"]!=sha256(k2.read_bytes()).hexdigest() or h0["gcd_weights_sha256"]!=h1["gcd_weights_sha256"]:
            raise ValueError("incompatible learned execution checkpoints")
        by[f'{seed}-{m["arm"]}']=score(generate(r,source,(b.compiled(),g.compiled(),*l.compile())),keys)
    return dict(input_sha256=sha256(raw).hexdigest(),label_sha256=sha256(keyraw).hexdigest(),
                source_groups=len({v["source_group"] for v in keys.values()}),answers=by)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,required=True);p.add_argument("--keys",type=Path,required=True)
    p.add_argument("--base",type=Path,required=True);p.add_argument("routers",type=Path,nargs="+")
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a),indent=2,allow_nan=False))
