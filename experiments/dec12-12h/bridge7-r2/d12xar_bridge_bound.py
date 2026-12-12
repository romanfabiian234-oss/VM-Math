"""Exact combinatorial certificate: no unary-permutation fit can be perfectly calibrated
under the identified F7-difference-only support of Bridge7. No forecasts required.
"""
from itertools import product,permutations
from fractions import Fraction as Q
from collections import Counter
from hashlib import sha256
from pathlib import Path
import argparse,json

def certify():
    vertices=range(7)
    E=[(i,j)for i in vertices for j in range(i+1,7)if j-i not in(1,6)]
    assert len(E)==14 and all(sum(v in e for e in E)==4 for v in vertices)
    # Orbit partition and exact sufficient-statistic sum for an arbitrary
    # destination carrier ordering (field coordinates merely reorder columns).
    orbits=0;partition=set()
    for m in permutations(vertices):
        if m[0]!=0:continue
        orb=[tuple((u+c)%7 for u in m)for c in vertices]
        assert not set(orb)&partition
        partition.update(orb)
        assert all(sorted(v)==list(vertices)for v in zip(*orb))
        orbits+=1
    assert len(partition)==5040 and orbits==720
    hist=Counter();tight=0
    for x in product(vertices,repeat=6):
        v=(*x,-sum(x)%7)
        # Every difference vector between two permutations has sum zero.
        # Checking the entire sum-zero superset needs no realizability assumption.
        D=sum(v[i]!=v[j]for i,j in E)
        H=sum((v[i]+v[j])%7==0 for i,j in E)
        if len(set(v))==1:
            assert D==0 and H==(14 if v[0]==0 else 0)
            continue
        assert len(set(v))>=3 and D>=7 and 7*H<=8*D
        tight+=int(7*H==8*D)
        hist[D,H]+=1
    assert sum(hist.values())==7**6-7 and tight>0
    x=list(vertices);x[0],x[2]=x[2],x[0]
    v=[(a-b)%7 for a,b in zip(x,vertices)]
    assert sum(v[i]!=v[j]for i,j in E)==7
    assert sum((v[i]+v[j])%7==0 for i,j in E)==8
    gap=(Q(1,7)-Q(1,5040))/(1+Q(8,7))
    assert gap==Q(719,10800)>Q(1,20)
    return dict(route='bridge7-unary-TV-certificate',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        translation_orbits=orbits,permutations=len(partition),zero_sum_vectors=7**6,constant=7,
        edges=E,nonconstant_D_min=min(d for d,h in hist),H_over_D_max=str(max(Q(h,d)for d,h in hist)),
        tight_vectors_in_superset=tight,transposition_example=[0,2],TV_lower_bound=str(gap),threshold='1/20',
        hist_D_H_count=sorted((d,h,m)for (d,h),m in hist.items()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);a=p.parse_args()
    result=certify()
    if a.out:
        with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=1)
    else:print(json.dumps(result))

