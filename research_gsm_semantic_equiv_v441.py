"""Separate exact traces, symbolic equality, and numerical collisions in frozen plans."""
import argparse
import collections
from itertools import permutations,product
import json
from pathlib import Path
import torch
from research_gsm_role_margin_v416 import Net,batch,panels,atomic_json,calc

def expression(p):
    """Return normalized numerator and monomial denominator, with independent variables."""
    a,b,c,u,v=p
    assert len({a,b,c})==3
    den=0
    if u in (0,1):
        num={1<<a:1,1<<b:(1 if u==0 else -1)}
    elif u==2:
        num={(1<<a)|(1<<b):1}
    else:
        num={1<<a:1}; den=1<<b
    if v in (0,1):
        num[den|(1<<c)]=1 if v==0 else -1
    elif v==2:
        num={z|(1<<c):coef for z,coef in num.items()}
    else:
        den|=1<<c
    assert not any(all(z&(1<<i) for z in num) for i in range(max(a,b,c)+1) if den&(1<<i))
    return tuple(sorted(num.items())),den

def run(p,n):
    a,b,c,u,v=p
    mid=calc(n[a],u,n[b])
    return None if mid is None else calc(mid,v,n[c])

def equivalent(nsteps, plans, proof_count):
    """Independent exact symbolic algebra check by evaluation on a finite separating grid.

    Multilinear numerator and monomial denominator give at most degree two in
    each variable upon cross multiplication. A full 3x3x3 interpolation grid
    distinguishes all such three-variable rational functions.
    """
    from fractions import Fraction as Q
    def point(p,n):
        a,b,c,u,v=p
        def arithmetic(a,o,b): return (lambda:a+b,lambda:a-b,lambda:a*b,lambda:a/b)[o]()
        return arithmetic(arithmetic(n[a],u,n[b]),v,n[c])
    canon_to_values={}; values_to_canon={}
    for row in plans:
        key=expression(row); vals=tuple(point(row,x) for x in product(map(Q,(1,2,7)),repeat=nsteps))
        if key in canon_to_values: assert canon_to_values[key]==vals
        if vals in values_to_canon: assert values_to_canon[vals]==key
        canon_to_values[key]=vals
        values_to_canon[vals]=key
    return dict(orientations=len(plans),distinct_classes=len(canon_to_values),independent_points=proof_count)

def eval_model(net,data,v):
    out=collections.Counter()
    net.eval()
    with torch.inference_mode():
        for lo in range(0,len(data),32):
            x,ps,ok,y,nums,ans=batch(data,v,range(lo,min(lo+32,len(data))))
            p,o=net(x,ps,ok);p=p.tolist();o=o.tolist()
            for i,ns in enumerate(nums):
                g=tuple(y[i].tolist());gold=expression(g)
                opts=[]
                for xyz,uv in product(permutations(range(len(ns)),3),product(range(4),repeat=2)):
                    plan=xyz+uv; answer=run(plan,ns)
                    if answer is None:continue
                    z=sum(p[i][h][j] for h,j in enumerate(xyz))+sum(o[i][h][j] for h,j in enumerate(uv))
                    opts.append((z,plan,answer))
                _,plan,answer=max(opts,key=lambda q:q[0])
                a,b,c,u,w=plan
                if u in (0,2):a,b=sorted((a,b))
                trace=(a,b,c,u,w)==g;semantic=expression(plan)==gold
                assert not semantic or answer==ans[i]
                out['n']+=1;out['strict_trace']+=trace;out['semantic_equivalent']+=semantic
                out['correct_answer']+=answer==ans[i]
                out['correct_answer_numeric_collision']+=answer==ans[i] and not semantic
                out['legal_rows_with_non_equivalent_plan_hitting_label']+=any(
                    x==ans[i] and expression(candidate)!=gold for _,candidate,x in opts)
    return dict(out)

def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','bundle','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    proofs=equivalent(3,[xyz+uv for xyz,uv in product(permutations(range(3)),product(range(4),repeat=2))],27)
    (T,D,H),v=panels(a.train,a.test);bundle=Path(a.bundle)
    rec=json.loads((bundle/'train-result.json').read_text())
    assert v==rec['vocab'] and [r['steps'] for r in rec['seeds']]==[6500,3566] and len(H)==66
    rows=[]
    for r in rec['seeds']:
        for arm in (0,1):
            n=Net(len(v)+2)
            n.load_state_dict(torch.load(bundle/'checkpoints'/f"seed-{r['seed']}-arm-{arm}-best.pt",weights_only=True,map_location='cpu'),strict=True)
            rows.append(dict(seed=r['seed'],arm=arm,r=eval_model(n,H,v)))
    atomic_json(a.out,dict(route='trace_symbolic_numeric_separation',proofs=proofs,diagnostic=len(H),rows=rows))
if __name__=='__main__':main()
