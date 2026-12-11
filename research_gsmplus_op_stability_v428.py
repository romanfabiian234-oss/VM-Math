"""Frozen TRAIN-only operator priors on arithmetic-verified author perturbations."""
import argparse,collections,hashlib,json,re
from pathlib import Path
from research_gsm_role_margin_v416 import atomic_json, screen, panels
from research_gsm_operator_retrieval_v423 import pair,preds
from audit_gsmplus_scope_v174 import PLUS_SHA
from audit_gsmplus_scope_v175 import FULL_SHA

def read(path,key):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=key: raise ValueError('unpinned input')
    return [json.loads(l) for l in b.splitlines()]
def val(r):
    _,p,nums,z=r
    a,b,c,x,y=p
    lhs=(nums[a],nums[b])
    if x in (0,2):lhs=tuple(sorted(lhs))
    return lhs,nums[c],x,y,z
def main():
    p=argparse.ArgumentParser()
    for k in ('train','test','full','mini','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    from research_gsm_role_margin_v416 import SHA
    t=read(a.train,SHA['train']); test=read(a.test,SHA['test'])
    official={r['question']:r['answer'] for r in test}
    Tr=[screen(r) for r in t];tr={x[0] for x in Tr if x is not None}
    train=panels(a.train,a.test,read_held=False)[0][0]
    mini={r['seed_question'] for r in read(a.mini,PLUS_SHA)}
    include={'distraction insertion','problem understanding'}
    pairs=collections.defaultdict(dict);rejected=collections.Counter()
    for row in read(a.full,FULL_SHA):
        f=row['perturbation_type'];q=row['seed_question']
        if f not in include or q not in official or q in mini:continue
        if not isinstance(row['answer'],str) or not re.fullmatch(r'[0-9]+',row['answer']):continue
        b=screen(dict(question=q,answer=official[q]))
        a2=screen(dict(question=row['question'],answer=row['solution'].split('####',1)[0]+'\n#### '+row['answer']))
        if b is None or a2 is None:
            rejected['not_strict_two_step']+=1;continue
        if b[0] in tr or a2[0] in tr or b[0]==a2[0] or val(b)!=val(a2):
            rejected['overlap_or_plan_not_preserved']+=1;continue
        if f=='distraction insertion':
            delta=collections.Counter(a2[2])-collections.Counter(b[2])
            if not collections.Counter(b[2])<=collections.Counter(a2[2]) or not (set(delta)-set(val(b)[0]+(val(b)[1],))):
                rejected['insertion_not_verified']+=1;continue
        pairs[f].setdefault(q,(b,a2))
    majority=collections.Counter(pair(train)).most_common(1)[0][0]
    results={}
    for key in sorted(include):
        g=list(pairs[key].values())
        h=[row for both in g for row in both]; gold=pair(h)
        if not g:
            results[key]={'pairs':0,'scores':{}};continue
        modes={'majority':[majority]*len(h)}
        for f,k in [('full',25),('goal',15)]:
            modes[f]=preds(train,h,f)(k)
        def s(p):
            ok=[a==b for a,b in zip(p,gold)]
            return dict(original=sum(ok[::2]),variant=sum(ok[1::2]),both=sum(ok[i] and ok[i+1] for i in range(0,len(h),2)),
                stable_wrong=sum(not ok[i] and not ok[i+1] and p[i]==p[i+1] for i in range(0,len(h),2)),
                exact_to_wrong=sum(ok[i] and not ok[i+1] for i in range(0,len(h),2)))
        results[key]={'pairs':len(g),'scores':{f:s(q) for f,q in modes.items()}}
    atomic_json(a.out,dict(route='frozen_operator_stability',results=results,rejected=dict(rejected),minimum_adoption_pairs=24,
                           scope='not sealed, previously studied GSM-Plus, no adaptation to held text'))
if __name__=='__main__':main()
