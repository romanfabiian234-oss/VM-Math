"""Learn the local role of unary signs, with a fixed arithmetic-benchmark check."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import time
import numpy as np

from bbh_arithmetic import expression

TOK=re.compile(r"[0-9]{1,6}|[a-z]|[()+*/-]")
CODES={"start":0,"atom":1,")":2,"(":3,"other_operator":4,"sign":5}
MATH={ast.Add:"+",ast.Sub:"-"}


def generate(r,n,variables=False):
    if not n:
        out=(r.choice("xyz") if variables and r.random()<.45 else str(r.randint(1,60)))
        return (r.choice(("+","-","--","+-")) if r.random()<.35 else "")+out
    k=r.randrange(n)
    a,b=generate(r,k,variables),generate(r,n-1-k,variables)
    v=f"({a}{r.choice('+-*/')}{b})"
    if r.random()<.4:v=r.choice(("+","-","-+"))+v
    return v


def roots(s):
    out={}
    for n in ast.walk(ast.parse(s,mode="eval").body):
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.USub,ast.UAdd)):
            if s[n.col_offset] not in "+-":raise ValueError("unexpected unary offset")
            out[n.col_offset]=1
        elif isinstance(n,ast.BinOp) and type(n.op) in MATH:
            candidates=[i for i in range(n.left.end_col_offset,n.right.col_offset) if s[i]==MATH[type(n.op)]]
            if len(candidates)!=1:raise ValueError("unexpected binary offset")
            out[candidates[0]]=0
    return out


def context(prev):
    if prev is None:return "start"
    if prev==")" or prev=="(":return prev
    if prev in "+-":return "sign"
    if prev in "+-*/":return "other_operator"
    return "atom"


def feature(sign,label,local):
    v=np.zeros(8,np.float32)
    v[int(sign=="-")]=1
    if local:v[2+CODES[label]]=1
    return v


def samples(q):
    s="".join(q.split())
    expected=roots(s)
    tokens=list(TOK.finditer(s))
    if "".join(m[0] for m in tokens)!=s:raise ValueError("token mismatch")
    out=[]
    prior=None
    for t in tokens:
        if t[0] in "+-":
            out.append((t[0],context(prior),expected[t.start()]))
        prior=t[0]
    if len(out)!=len(expected):raise ValueError("sign mismatch")
    return out


def train(rows,local,seed):
    x=np.array([feature(o,k,local) for o,k,_ in rows])
    y=np.array([v for _,_,v in rows],np.float32)
    w=np.random.default_rng(seed).normal(0,.1,8).astype(np.float32)
    start=time.perf_counter()
    for _ in range(180):
        p=1/(1+np.exp(-np.clip(x@w,-25,25)))
        w-=.7*(x.T@(p-y)/len(y)+.001*w)
    return w,time.perf_counter()-start


def predict(sign,label,w,local):
    return int(feature(sign,label,local)@w>=0)


def certificate(w):
    # Exhaust all 12 allowed local cases of the arithmetic lexer.
    return all(predict(s,k,w,True)==int(k not in ("atom",")"))
               for s in "+-" for k in CODES)


def score(rows,w,local):
    c=Counter(expressions=len(rows))
    for q in rows:
        signs=samples(q)
        c["signs"]+=len(signs)
        right=sum(predict(o,k,w,local)==v for o,k,v in signs)
        c["signs_right"]+=right
        c["whole_expression_right"]+=int(right==len(signs))
    return c


def run(out,ck,bbh):
    start=time.process_time()
    t=random.Random(88413)
    train_rows=[x for i in range(480) for x in samples(generate(t,i%4)) ]
    r=random.Random(524185)
    high=[generate(r,7+i%6,True) for i in range(240)]
    h=bbh.read_bytes()
    if len(h)>25000:raise ValueError("dataset_bound")
    rows=json.loads(h)["examples"]
    if len(rows)>300:raise ValueError("dataset_bound")
    external=[expression(r["input"]) for r in rows]
    w={}
    stats={}
    for seed in (7,23,41):
        for local in (False,True):
            key=f"s{seed}_{'context' if local else 'sign_only'}"
            v,time_s=train(train_rows,local,seed)
            w[key]=v
            stats[key]={"train_wall_s":time_s,"certificate":certificate(v) if local else None}
    np.savez_compressed(ck,**w)
    with np.load(ck,allow_pickle=False) as f:
        for key,z in stats.items():
            local=key.endswith("context")
            z["panels"]={"long_variables":score(high,f[key],local),"external":score(external,f[key],local)}
    out.write_text(json.dumps({"models":stats,"training_signs":len(train_rows),
        "external_sha256":hashlib.sha256(h).hexdigest(),"cpu_s":time.process_time()-start,
        "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024},sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bbh",type=Path)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights,a.bbh)
