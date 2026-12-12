"""Cross-check both exact executors, including non-integral and coarsening orbits."""
from collections import Counter
from pathlib import Path
from fractions import Fraction
from itertools import product
from math import gcd
import argparse,json,hashlib
import d12xar_measurement as M
import d12xsr_rational_unit_orbits as O
import d12xsr_quantity_intent as Q

def verify():
    counts=Counter()
    # Enumerate the displays first (not primitive parameters) and
    # independently recover their orbit and domain predicates.
    for a,b,c in product(range(1,26),repeat=3):
        t=gcd(b,c);r,s=b//t,c//t
        assert gcd(r,s)==1 and M.contract((a,b,c))==Fraction(a*r,s)
        v=M.stages((a,b,c));assert v==O.execute(a,b,c)
        # Test the gcd theorem in the opposite direction:
        # when integral q, A=q/r by coprimality. Do not use a//s.
        q=Fraction(a*b,c)
        if q.denominator!=1:
            assert v==(None,)*5
        else:
            assert q.numerator%r==0
            A=q.numerator//r
            assert tuple(j is not None for j in v)==(True,A%t==0,s==1,r==1,t%A==0)
        for k in (Fraction(1,2),Fraction(3,2),Fraction(1,3),Fraction(5,3),Fraction(2,5),Fraction(5,7)):
            assert (t%k.denominator==0)==(k*b==int(k*b)and k*c==int(k*c))
            if t%k.denominator:continue
            y=a,int(k*b),int(k*c)
            assert M.contract(y)==q
            w=M.stages(y);assert w==O.execute(*y)and all(v[i]==w[i]for i in (0,2,3))
            counts.update(integral_rational_coordinates=1,coarsened=int(k<1),refined=int(k>1))
        counts['base']+=1
    return dict(counts)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path);a=p.parse_args()
    result=dict(route='stage_orbit_crosscheck',source_sha=sha(__file__),pins={m.__name__:sha(m.__file__)for m in (M,O,Q)},counts=verify())
    if a.out:
        with a.out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True)
    else:print(json.dumps(result,indent=2,sort_keys=True))
