"""Why a unique legal two-hop plan can be a wrong teacher target.

Arithmetic progression a < b < c implies a+c=2b. Then the three-input
arithmetic mean equals b and also equals (a+c)-b. Replacing c by c+3
keeps an integer mean, but the two functions predict b+1 and b+3. This
is a mathematical counterexample to extending a numerical fit into a
function-equivalence claim. No corpus, prevalence or deployment claims.
"""
from itertools import combinations,permutations
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import json,argparse
import d12xar_symbol as S
def exact_mean(x):
    s=sum(x)
    if s%3==0:return s//3
def run():
    p,_=S.build()
    groups=defaultdict(Counter)
    certificate=None;all_funcs=set(range(len(p)))
    assignments=0
    for x in combinations(range(1,31),3):
        y=exact_mean(x)
        if y is None:continue
        v=groups['progression' if x[0]+x[2]==2*x[1] else 'other']
        v['worlds']+=1
        ids={j for j,q in enumerate(p)if S.D.Q.value(q,x)==y}
        all_funcs.intersection_update(ids)
        v['numeric_hits']+=int(bool(ids))
        v['unique']+=int(len(ids)==1)
        if x[0]+x[2]==2*x[1]:
            assert y==x[1]
            alias=(0,2,1,0,1);new=x[:2]+(x[2]+3,)
            assert S.D.evaluate(alias,x)==y
            assert S.D.evaluate(alias,new)==y+3 and exact_mean(new)==y+1
            assert S.E.key(alias)in {S.E.key(p[j])for j in ids}
            v['legal_separators']+=1
            if len(ids)==1:
                for xx in permutations(x):
                    matches=[q for q in p if S.D.Q.value(q,xx)==y]
                    assert len(matches)==1
                    alt=tuple(a+3 if a==x[2]else a for a in xx)
                    assert S.D.evaluate(matches[0],alt)==y+3 and exact_mean(alt)==y+1
                    assignments+=1
                if certificate is None:
                    certificate=dict(x=x,y=y,spurious=alias,alternate=new,mean=y+1,spurious_value=y+3)
    assert not all_funcs and certificate and assignments==groups['progression']['unique']*6
    return dict(route='numeric_uniqueness_counterexample',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        sorted_distinct_1_to_30=groups,verified_ordered_unique_ap=assignments,example=certificate,classes=len(p),
        globally_agreeing_classes_in_scan=len(all_funcs),limits='Only selected integer-mean domain. Uniqueness among 80 old classes is a numerical fact, not a proof that a task has two steps. Sorted magnitude worlds not independent language items.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    with a.out.open('x')as f:json.dump(run(),f,indent=2,sort_keys=True)
if __name__=='__main__':main()
