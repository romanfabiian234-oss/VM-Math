"""Combine certified scratch components in a bounded assignment-language circuit."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np
from binding_pointer import ALPH,choose
from bracket_certificate import cert
from certified_learned_syntax import rank_certificate
from expression_eval import Unsupported,execute,parse
from learned_syntax import OPS,unwrap
from unary_learning import certificate,context,generate,predict

TOKEN=re.compile(r"\d{1,3}|[a-p]|[()+*/-]")
BIND=re.compile(r"Let ([a-p]) = ([0-9a-p()+*/-]+)")
ASK=re.compile(r"Evaluate ([0-9a-p()+*/-]+)")


class Circuit:
    def __init__(self,rank,depth,sign,binding):
        if (not rank_certificate(rank,110)["safe"] or not cert(depth,64)["safe"]
                or not certificate(sign) or not binding[-4]>0):
            raise ValueError("missing bounded certificate")
        self.rank=rank
        self.depth=depth
        self.sign=sign
        self.binding=binding

    def program(self,expr,keys,values):
        tokens=TOKEN.findall(expr)
        if "".join(tokens)!=expr or not 1<=len(tokens)<=110:
            raise Unsupported("token_bound")
        a,*update=self.depth
        def visit(ts,level):
            ts=unwrap(ts)
            if len(ts)==1:
                q=ts[0]
                if q.isdigit():return [("number",q)]
                if q in ALPH:
                    row=(keys,values,len(keys),q,None)
                    k=choose(row,self.binding,"mask")
                    if k is None:raise Unsupported("unbound")
                    return [("number",str(values[k]))]
            if level>20:
                raise Unsupported("depth")
            h=0
            opts=[]
            prev=None
            for j,t in enumerate(ts):
                if h==0 and t in OPS and (t in "*/" or not predict(t,context(prev),self.sign,True)):
                    x=np.float32(j/max(1,len(ts)-1))
                    z=np.float32(self.rank[OPS.index(t)]+x*self.rank[4])
                    opts.append((float(z),j))
                h=round(a*h+update[0 if t=="(" else 1 if t==")" else 2])
                if not 0<=h<=64:raise Unsupported("balance")
                prev=t
            if h:raise Unsupported("balance")
            if opts:
                _,j=max(opts)
                return visit(ts[:j],level+1)+visit(ts[j+1:],level+1)+[("binary",ts[j])]
            if len(ts)>1 and ts[0] in "+-":
                return visit(ts[1:],level+1)+[("unary",ts[0])]
            raise Unsupported("syntax")
        return visit(tokens,0)

    def evaluate(self,text):
        rows=split(text)
        k=[]
        v=[]
        for name,exp in rows[:-1]:
            got=execute(self.program(exp,k,v),Q)
            k.append(name)
            v.append(got)
        return execute(self.program(rows[-1][1],k,v),Q)


def split(text):
    if not isinstance(text,str) or len(text)>1000:
        raise Unsupported("source_bound")
    items=text.split("; ")
    if not 2<=len(items)<=14:
        raise Unsupported("row_bound")
    result=[]
    for x in items[:-1]:
        m=BIND.fullmatch(x)
        if m is None:raise Unsupported("binding_form")
        result.append((m[1],m[2]))
    m=ASK.fullmatch(items[-1])
    if m is None:raise Unsupported("goal_form")
    return result+[(None,m[1])]


def reference(text):
    env={}
    rows=split(text)
    for name,x in rows:
        p=parse(x,bindings=env)
        p=[("number",str(env[k])) if t=="variable" else (t,k) for t,k in p]
        result=execute(p,Q)
        if name is None:return result
        env[name]=result
    raise Unsupported("goal")


def panel(seed,n,long):
    r=random.Random(seed)
    out=[]
    for j in range(n):
        names=r.sample("ghijklmn",3)
        table=str.maketrans(dict(zip("xyz",names,strict=True)))
        t=[f"Let {k} = {r.randrange(1,21)}" for k in names]
        for i in range(9 if long else 3):
            k=r.choice(names)
            t.append(f"Let {k} = "+generate(r,1+(i%3),True).translate(table))
        t.append("Evaluate "+generate(r,8 if long else 4,True).translate(table))
        out.append("; ".join(t))
    return out


def run(root):
    start=time.process_time()
    inputs={"regular":panel(71421,180,False),"long_rebinding":panel(91422,180,True),
            "invalid":["Let a = b; Let b = 2; Evaluate a","Let a = 2; Evaluate (a+2",
                       "Let a = 0; Evaluate 18/a","Let a = a+2; Evaluate a"]}
    reference_rows={}
    for k,p in inputs.items():
        answers=[]
        for line in p:
            try:answers.append(reference(line))
            except (Unsupported,ValueError,ArithmeticError):answers.append(None)
        reference_rows[k]=answers
    paths=("learned-syntax","learned-bracket-state","unary-learning","binding-pointer")
    f=[np.load(root/(p+".npz"),allow_pickle=False) for p in paths]
    reports={}
    try:
        for seed in (7,23,41):
            m=Circuit(f[0][f"s{seed}_scope"],f[1][str(seed)],f[2][f"s{seed}_context"],f[3][f"s{seed}_mask"])
            cset={}
            for k,rows in inputs.items():
                c=Counter(n=len(rows))
                for text,want in zip(rows,reference_rows[k],strict=True):
                    try:got=m.evaluate(text)
                    except (Unsupported,ValueError,ArithmeticError):
                        c["correct_refusal" if want is None else "wrong_refusal"]+=1
                        continue
                    c["right" if want==got else "wrong_acceptance"]+=1
                cset[k]=c
            reports[seed]=cset
    finally:
        for z in f:z.close()
    return {"panels":reports,"no_training":True,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint_dir",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint_dir),sort_keys=True,indent=2)+"\n")
