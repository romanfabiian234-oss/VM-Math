"""Check answer-blind constrained complete-plan inference over frozen V418 weights."""
import argparse,collections,json,math
from itertools import permutations,product
from pathlib import Path
import torch
from research_gsm_role_margin_v416 import atomic_json,batch,Net,panels,calc

def decode(n,v,data,counts,weights):
    stats={str(w):collections.Counter() for w in weights}
    n.eval()
    with torch.inference_mode():
        for lo in range(0,len(data),32):
            x,p,ok,truth,nums,answers=batch(data,v,range(lo,min(lo+32,len(data))))
            ptr,op=n(x,p,ok); ptr=ptr.tolist(); op=op.tolist()
            for i,ns in enumerate(nums):
                gold=tuple(truth[i].tolist())
                # Build scored candidate lattice with consistent commutative representatives.
                lattice=[]
                for (a,b,c),(u,w) in product(permutations(range(len(ns)),3),product(range(4),repeat=2)):
                    intermediate=calc(ns[a],u,ns[b])
                    ans=None if intermediate is None else calc(intermediate,w,ns[c])
                    score=ptr[i][0][a]+ptr[i][1][b]+ptr[i][2][c]+op[i][0][u]+op[i][1][w]
                    aa,bb=sorted((a,b)) if u in (0,2) else (a,b)
                    lattice.append(((aa,bb,c,u,w),score,ans))
                assert any(row[0]==gold and row[2]==answers[i] for row in lattice)
                for w in weights:
                    st=stats[str(w)]; st['n']+=1
                    eligible=[r for r in lattice if w is None or r[2] is not None]
                    plan,_,ans=max(eligible,key=lambda row:row[1]+(0 if w is None else w*counts[row[0][-2:]]))
                    st['exact_plan']+=plan==gold;st['exact_answer']+=ans==answers[i];st['valid']+=ans is not None
                    st['operator_pair']+=plan[-2:]==gold[-2:]
                    st['candidate_count']+=len(eligible)
    return {k:dict(row) for k,row in stats.items()}

def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','bundle','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    (T,D,H),v=panels(a.train,a.test);b=Path(a.bundle)
    rec=json.loads((b/'train-result.json').read_text())
    if v!=rec['vocab'] or len(H)!=66 or [r['steps'] for r in rec['seeds']]!=[6500,3566]:
        raise ValueError('unexpected diagnostic identity')
    C=collections.Counter(tuple(r[1][-2:]) for r in T)
    cnt={o:math.log(C[o]+1) for o in product(range(4),repeat=2)}
    rows=[]
    for r in rec['seeds']:
        for arm in (0,1):
            n=Net(len(v)+2)
            n.load_state_dict(torch.load(b/'checkpoints'/f"seed-{r['seed']}-arm-{arm}-best.pt",
                weights_only=True,map_location='cpu'),strict=True)
            weights=(None,0.,.25,1.)
            d=decode(n,v,D,cnt,weights)
            choice=max(weights[1:],key=lambda w:(d[str(w)]['exact_plan'],d[str(w)]['operator_pair'],-w))
            h=decode(n,v,H,cnt,tuple(dict.fromkeys((None,0.,choice))))
            rows.append(dict(seed=r['seed'],arm=arm,dev=d,diagnostic=h,choice=choice))
    atomic_json(a.out,dict(route='frozen_integer_execution_filter',rows=rows,diagnostic=len(H)))
if __name__=='__main__':main()
