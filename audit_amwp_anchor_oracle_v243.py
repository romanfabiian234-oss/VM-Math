"""Labeled-anchor finite-difference diagnostic, not a VM-Math accuracy test."""
import argparse,json
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from audit_amwp_numeric_intervention_v241 import signature,norm,readints,PINS,build
from experiment_queue import atomic,read
def audit(root,scope):
 raw={k:(root/(k+'.json')).read_bytes() for k in PINS}
 assert all(sha256(x).hexdigest()==PINS[k] for k,x in raw.items())
 p={k:json.loads(x) for k,x in raw.items()}
 pinned=read(scope)['strict_category_seals']['M3']
 assert pinned==build(root,'M3') and pinned['admitted']
 lookup={str(x['index']):x for x in p['multiArith']};gsm={norm(x['question']) for x in p['gsm8k']}
 c=Counter();seen=set();roots=set();slot_total=0;cases=[]
 for source in p['generated_adversarial_examples'].values():
    id=source['orig_index']; q,v0=source['Originals']; v0=readints(v0); key=norm(q)
    if key in seen or key in gsm or id not in lookup:continue
    row=lookup[id]
    if key!=norm(row['question']) or v0!=readints(row['final_ans']):continue
    seen.add(key);sig,nums=signature(q)
    if sig is None or not 2<=len(nums)<=8 or v0 is None:continue
    # Preserve conflicting-label rejection before choosing any oracle example.
    d=defaultdict(set)
    for q1,v1 in source['M3']:
        form,n=signature(q1);v1=readints(v1)
        if form!=sig or len(n)!=len(nums) or v1 is None:continue
        changed=[i for i,(a,b) in enumerate(zip(nums,n)) if a!=b]
        if len(changed)==1:d[changed[0],n[changed[0]]-nums[changed[0]]].add(v1)
    per=defaultdict(list)
    for (i,dx),v in d.items():
        if len(v)==1 and next(iter(v))!=v0:per[i].append((dx,next(iter(v))))
    if sum(map(len,per.values()))<3:continue
    for i,edits in per.items():
        slot_total+=1
        if len(edits)<3:continue
        lo=sorted([(dx,y) for dx,y in edits if dx<0],reverse=True)
        hi=sorted((dx,y) for dx,y in edits if dx>0)
        if not(lo and hi):continue
        roots.add(id);c['two_sided_slots']+=1
        for kind,ref,hold in [('below_to_above',lo[0],hi),('above_to_below',hi[0],lo)]:
            slope=Fraction(ref[1]-v0,ref[0]);c['slope_is_fractional']+=slope.denominator!=1
            for dx,y in hold:
                guess=v0+slope*dx
                c[f'{kind}_cases']+=1;c[f'{kind}_success']+=guess==y
                c['persistence_exact']+=v0==y
                c['plus_copy']+=v0+dx==y;c['minus_copy']+=v0-dx==y
                cases.append((id,i,kind,dx,guess==y))
 return dict(counts=dict(c),two_sided_roots=len(roots),all_changed_slots=slot_total,full_admitted_roots=pinned['counts']['paired_roots'],
             seal=sha256(json.dumps(cases,separators=(',',':')).encode()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','scope','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',type=int,choices=[1],required=True)
 a=p.parse_args();atomic(a.out,audit(a.root,a.scope))
