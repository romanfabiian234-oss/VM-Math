"""Post-training diagnostic: confidence, role validity and unseen sign/scope triads."""
import argparse
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch

from audit_learned_rational_input import hash_doc
from audit_wallace_affine import input_pair
from learned_infix_binding import lex_side,Binder
from portable_optimizer import public_model
from train_infix_binding import side_values
from train_unary_rational import oracle

TRIADS=(
 ("-(4*x+3)","-4*x-3","-(4*x-3)"),
 ("-(9-2*x)","2*x-9","-(9+2*x)"),
 ("7-(-x*5)","7+5x","7-(-(-x*5))"),
 ("-(-12*x+3)","12*x-3","-(-12*x-3)"),
 ("-((3*x)-1)","-3x+1","-((3*x)+1)"),
 ("+(-(-2*x)-8)","2*x-8","-(+(-2*x)-8)"),
 ("(-x)*(-6)+(-4)","6*x-4","(-x)*(+6)+(-4)"),
 ("+(-(2*x)-3)","-2*x-3","-(+(2*x)-3)"),
 ("(-3)*(-x)-(+9)","3*x-9","(-3)*(+x)-(+9)"),
 ("7-(x*(-4))","7+4*x","7+(x*(-4))"),
 ("-(-7+9*x)","7-9*x","-(+7+9*x)"),
 ("8-(-(7*x))","8+7*x","8+(-(7*x))"),
)
INVALID=("3**x+2","4*x+*7","x*+3*/7","4(x+3","4(x+3))","x+7+4)",
         "(x+4)7(","-6*x-4(","x*(4+3)+","x+2*3-","4x+--*3","(x+3)4(",
         "4(x)-(3))","9+(*x)2","7**(x)+4","4*x(3(",
         "7-(/x)*3","8*x+()1","((3x))+4)","5**x**7")
# Some malformed examples are outside the lexer's token vocabulary; distinguish them.


def independent(s):
    ans=oracle(input_pair(s+"=1")[1],None)[0][3]
    return int(ans[0]),1-int(ans[1])


def seal():
    ts=[(forms,[independent(s) for s in forms]) for forms in TRIADS]
    assert all(r[0]==r[1] and r[0]!=r[2] for _,r in ts)
    return dict(input_sha256=hash_doc((TRIADS,INVALID)),reference_sha256=hash_doc(ts)),ts


@torch.inference_mode()
def predict(m,s,d):
    try:t,p,_=lex_side(s)
    except ValueError:return None,None,"lexical"
    z=m(torch.tensor(t[None]),torch.tensor(p[None]),d).softmax(2)[0]
    q=z.argmax(1).tolist();confidence=float(z.max(1).values.min())
    if len({b//2 for b in q})!=2:return None,confidence,"collision"
    return side_values(s,q),confidence,"admitted"


def check(m,d,s,triads):
    t=perf_counter(); hit=total=admitted=0; results=[];rejects=[]
    for forms,expected in triads:
        z=[predict(m,f,d) for f in forms]
        flags=[v[0]==w for v,w in zip(z,expected)]
        hit+=all(flags);total+=sum(flags)
        results.append(flags)
    for q in INVALID:
        a,c,b=predict(m,q,d);admitted+=a is not None
        rejects.append([b,c])
    return dict(seal=s,triads_all_exact=hit,triads_n=len(triads),formulas_exact=total,formula_n=3*len(triads),
                syntax_invalid_accepted=admitted,invalid_n=len(INVALID),invalid_accepted_confident_90=sum(
                    a=="admitted" and c>=.90 for a,c in rejects),triad_flags=results,invalid_details=rejects,
                wall_seconds=perf_counter()-t)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--seal",action="store_true")
    p.add_argument("--weights",type=Path,nargs=2);p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=1);a=p.parse_args()
    s,t=seal()
    if a.seal:print(json.dumps(s,indent=2))
    else:
        if a.weights is None or a.out is None:p.error("need both weight depths and out")
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1);c=process_time()
        o={}
        for f in a.weights:
            w,m=public_model(f);nn=Binder().eval();nn.load_state_dict(w);d=m["depth"]
            o[str(d)]=check(nn,d,s,t);o[str(d)]["seed"]=m["seed"]
        result=dict(seal=s,results=o,cpu_seconds=process_time()-c)
        a.out.parent.mkdir(parents=True,exist_ok=True);tmp=a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(a.out)
        print(json.dumps(result))
