"""Compose two scratch-learned components after bounded numerical certification."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import resource
import time

import numpy as np
from bracket_certificate import cert
from expression_eval import Unsupported,execute,parse
from learned_syntax import OPS,TOKEN,generation,program,unwrap


def rank_certificate(w,max_len):
    if len(w)!=7 or not np.isfinite(w).all() or max(abs(w))>1e3 or not 3<=max_len<=110:
        raise ValueError("rank_bound")
    a,b,c,d,position,*_=map(lambda q:Q(float(q)),w)
    gap1=min(a,b)-max(c,d)-abs(position)
    gap2=position/(max_len-1)-max(abs(a-b),abs(c-d))
    guard=Q(32,2**24)*sum(map(abs,(a,b,c,d,position)))
    return {"max_tokens":max_len,"across_priority_margin":float(gap1),
            "within_priority_margin":float(gap2),"float32_guard":float(guard),
            "safe":position>0 and min(gap1,gap2)>guard}


def build(text,rank,scope,max_len=110):
    if not isinstance(text,str) or len(text)>330:
        raise Unsupported("length")
    ts=TOKEN.findall(text)
    if "".join(ts)!=text or not 1<=len(ts)<=max_len:
        raise Unsupported("tokens")
    a,*update=scope
    def visit(tokens,level):
        tt=unwrap(tokens)
        if len(tt)==1 and tt[0].isdigit():
            return [("number",tt[0])]
        if level>18:
            raise Unsupported("recursion_bound")
        h=0
        leaders=[]
        for j,word in enumerate(tt):
            if word in OPS and h==0:
                pos=np.float32(j/(len(tt)-1))
                score=np.float32(rank[OPS.index(word)]+pos*rank[4])
                leaders.append((float(score),j))
            event=0 if word=="(" else 1 if word==")" else 2
            h=round(a*h+update[event])
            if h<0 or h>64:
                raise Unsupported("scope")
        if h or not leaders:
            raise Unsupported("scope")
        _,j=max(leaders)
        return visit(tt[:j],level+1)+visit(tt[j+1:],level+1)+[("binary",tt[j])]
    return visit(ts,0)


def score(rows,func):
    v=Counter(total=len(rows))
    t=time.perf_counter()
    for s in rows:
        gt=parse(s)
        try:p=func(s)
        except Unsupported:
            v["refused"]+=1
            continue
        v["program_exact"]+=int(p==gt)
        try:a=execute(gt,Q)
        except ArithmeticError:
            v["undefined_reference"]+=1
            continue
        try:b=execute(p,Q)
        except ArithmeticError:
            v["wrong"]+=1
            continue
        v["answer_exact"]+=int(a==b)
        v["wrong"]+=int(a!=b)
    return {"counts":v,"wall_s":time.perf_counter()-t}


def run(rankfile,scopefile):
    started=time.process_time()
    panels={"mixed":generation(883111,240,(6,8,10,12)),
            "chains":generation(188721,240,(11,12,13,14),True)}
    data={}
    with np.load(rankfile,allow_pickle=False) as rr,np.load(scopefile,allow_pickle=False) as sc:
        for seed in (7,23,41):
            w,r=rr[f"s{seed}_scope"],sc[str(seed)]
            ck1,ck2=rank_certificate(w,110),cert(r,64)
            if not ck1["safe"] or not ck2["safe"]:
                raise ValueError("insufficient proof")
            results={k:{"trained_both":score(x,lambda s:build(s,w,r)),
                        "true_scope_control":score(x,lambda s:program(s,w,"scope"))}
                     for k,x in panels.items()}
            data[seed]={"rank_certificate":ck1,"scope_certificate":ck2,"panels":results}
    return {"models":data,"cpu_s":time.process_time()-started,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank",type=Path)
    p.add_argument("scope",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.rank,a.scope),sort_keys=True,indent=2)+"\n")
