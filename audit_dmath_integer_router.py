"""Evaluate frozen fractional routing on blind-reviewed DMath integer narratives."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
import torch

from audit_dmath_fraction_scope import TOKEN,norm
from discrete_rational_runtime import rational
from portable_optimizer import public_model
from train_discrete_fraction import Gate
from train_discrete_gcd import Cells
from train_discrete_rational import Local
from train_fraction_question_diversity import V,pack
from train_fraction_scope_factor import Factor
from train_fraction_word_router import ADD,SUB,REJECT,words

INPUT="f5caa591e58a94b410d2c83425d44fdf04daa7b7607618c8a7bf4a0cb090ee11"
KEY="e13d25847ed0c47afda82ffe7944569fc08738e1b90060d2adb417690fd91765"
OP={ADD:"ADD",SUB:"SUB",REJECT:"REJECT"}


def annotate(source):
    numbers=[]
    def mask(m):
        q=f"<q{len(numbers)}>"
        numbers.append(int(m[0]))
        return q
    x=TOKEN.sub(mask,norm(source).strip()).strip()
    if len(numbers)!=2:raise ValueError("not exactly two source integers")
    # Formatting only: separate the final sentence, with a fallback for
    # a standalone question. The rule doesn't read names, roles or operation.
    parts=re.split(r"(?<=[.?!])\s+",x)
    story=" ".join(parts[:-1])
    request=parts[-1]
    return story+" <break> "+request,numbers


def load_backend(directory,seed):
    def get(name,cls):
        p=directory/name
        state,meta=public_model(p)
        m=cls().eval()
        m.load_state_dict(state)
        return m,meta,sha256(p.read_bytes()).hexdigest()
    c,_,ca=get(f"neural-gcd-discrete-v1-{seed}-step600.npz",Cells)
    g,gm,ga=get(f"neural-division-fraction-v1-{seed}-step350.npz",Gate)
    l,lm,_=get(f"neural-rational-algebra-v1-{seed}-step360.npz",Local)
    if lm["gcd_weights_sha256"]!=ca or gm["gcd_weights_sha256"]!=ca or lm["division_gate_sha256"]!=ga:
        raise ValueError("wrong arithmetic lineage")
    return c.compiled(),g.compiled(),*l.compile()


def execute(p,pointer,values,backend):
    if p==REJECT:return "rejected",None
    if pointer[0]==pointer[1]:return "same_operand",None
    a,b=[values[i] for i in pointer]
    w=max(1,a.bit_length(),b.bit_length())
    parts=[np.asarray([[int(d) for d in f"{n:0{w}b}"]],dtype=np.uint8) for n in (a,1,b,1)]
    neg,top,den,valid,_=rational(*parts,np.asarray([p==SUB],dtype=np.uint8),*backend)
    if valid[0]!=1:return "arithmetic_invalid",None
    n,d=[int("".join(map(str,v[0])),2) for v in (top,den)]
    return "ok",("-" if neg[0] else "")+str(n)+(f"/{d}" if d!=1 else "")


def verify_inputs(a,b):
    if sha256(a).hexdigest()!=INPUT or sha256(b).hexdigest()!=KEY:raise ValueError("not the reviewed source")
    return json.loads(a),json.loads(b)


@torch.inference_mode()
def run(cfg):
    questions,truth=verify_inputs(cfg.questions.read_bytes(),cfg.key.read_bytes())
    a=[annotate(row["question"]) for row in questions]
    texts,values=zip(*a)
    x,p,n,*_=pack([(w,REJECT,[0,1]) for w in texts])
    out={}
    for path in cfg.routers:
        s,meta=public_model(path);seed=meta["seed"]
        model=Factor().eval();model.load_state_dict(s)
        backend=load_backend(cfg.base,seed)
        j,i,sc,r,*_=model.details(x,p,n)
        joint=j.argmax(1);scope=sc.argmax(1)
        mode={"joint":joint,"factor":torch.where(scope.eq(1),i.argmax(1),REJECT)}
        measures={}
        ptr=r.argmax(2).tolist()
        for name,act in mode.items():
            raw=[];ok=Counter();by_total=Counter();arith=0
            for b,(row,v,nc) in enumerate(zip(questions,values,act.tolist())):
                id=row["id"]
                status,result=execute(nc,ptr[b],v,backend)
                gold=truth[id]
                roles=[v[k] for k in ptr[b]]
                actual=[int(k) for k in gold["operands"]]
                role=(roles==actual or (gold["op"]=="ADD" and roles==actual[::-1]))
                route_ok=OP[nc]==gold["op"] and role
                exact=route_ok and status=="ok" and result==gold["value"]
                primary=id!="D15"
                if primary:
                    by_total[gold["op"]]+=1;ok[gold["op"]]+=int(exact)
                arith+=int(route_ok and not exact)
                raw.append(dict(id=id,primary=primary,operation=OP[nc],target_operator=gold["op"],status=status,
                                role_match=bool(role),route_correct=bool(route_ok),exact=bool(exact)))
            primary=[r for r in raw if r["primary"]]
            rose={z["id"]:z["exact"] for z in raw if z["id"] in ("D01","D13")}
            measures[name]=dict(n=len(primary),exact=sum(j["exact"] for j in primary),
                outcomes=raw,primary_by_operator={op:dict(correct=ok[op],total=by_total[op]) for op in ("ADD","SUB")},
                conditional_arithmetic_errors=arith,forced_refusals=sum(j["operation"]=="REJECT" for j in primary),
                cluster_complete_confirmed=sum(j["exact"] for j in primary if j["id"] not in rose)+int(all(rose.values())),
                clusters=14)
        out[str(seed)]=dict(**measures,scope_predicted_valid=int(scope.sum()),uncased_oov=sum(sum(v not in V for v in words(t)) for t in texts))
    return dict(question_sha256=INPUT,author_map_sha256=KEY,primary_case_count=15,
                diagnostic_exclusion={"D15":"same numeric answer but different interpretation of the unit"},
                outputs=out,authors_used_for_fit=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--questions",required=True,type=Path);p.add_argument("--key",required=True,type=Path)
    p.add_argument("--base",required=True,type=Path);p.add_argument("routers",nargs="+",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(run(a),indent=2,allow_nan=False))
