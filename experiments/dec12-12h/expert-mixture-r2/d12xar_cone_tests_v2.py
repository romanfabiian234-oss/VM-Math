"""Independent dimension-two envelope oracle + multi-dimensional witness replay."""
from pathlib import Path
from fractions import Fraction
from collections import Counter
from hashlib import sha256
from itertools import product,combinations
import random,json,argparse
import d12xar_cone_v2 as C
def oracle(rows,allow,good):
    lines=[(Fraction(a)-Fraction(b),Fraction(b))for a,b in rows]
    crosses={Fraction(0),Fraction(1)}
    for i,j in combinations(allow,2):
        a,b=lines[i];c,d=lines[j]
        if a!=c:
            q=Fraction(d-b,a-c)
            if 0<=q<=1:crosses.add(q)
    xs=sorted(crosses)
    for x in xs+[(l+r)/2 for l,r in zip(xs,xs[1:])]:
        winner=min(allow,key=lambda i:(-(lines[i][0]*x+lines[i][1]),i))
        if winner in good:return True
    return False
def replay(mat,allow,targets,evidence):
    # No reuse of integerization or solver verification.
    success,checks=evidence;byid=dict(checks)
    if success:
        chosen,proof=checks[-1];w=proof['weights'];q=sum(w)
        assert chosen in targets and min(w)>=0 and q>0
        winner=min(allow,key=lambda i:(-sum(Fraction(x)*v for x,v in zip(mat[i],w)),i))
        assert winner in targets
    else:
        assert set(byid)==set(targets)
        for i,proof in checks:
            y=proof['block'];n=len(mat[i]);totals=[0]*n
            assert 0<len(y)<=n+1 and any(j<i for j in y)
            for j,v in y.items():
                assert v>0 and (j==-1 or j in allow and j not in targets)
                if j==-1:delta=(1,)*n
                else:
                    delta=tuple(Fraction(a)-Fraction(b)for a,b in zip(mat[i],mat[j]))
                    from math import gcd
                    den=max(x.denominator for x in delta)
                    num=[int(x*den)for x in delta]
                    g=gcd(*num)or 1
                    delta=tuple(a//g for a in num)
                totals=[x+v*z for x,z in zip(totals,delta)]
            assert max(totals)<=0
def run():
    count=Counter();dims=Counter();rng=random.Random(9032);maxstep=0
    def one(matrix,allow,targets,tag):
        nonlocal maxstep
        val=C.classify(matrix,allow,targets)
        replay(matrix,allow,targets,val)
        if len(matrix[0])==2:assert val[0]==oracle(matrix,allow,targets)
        count[tag]+=1;count[tag+'_success']+=int(val[0])
        for w,p in val[1]:
            maxstep=max(maxstep,p['steps'])
            if 'block'in p:dims[len(p['block'])]+=1
        return val[0]
    # All 3-path integer [-1,1]^2 score tables, all nonempty targets.
    for v in product(range(-1,2),repeat=6):
        rows=[v[i:i+2]for i in range(0,6,2)]
        for mask in range(1,8):
            one(rows,[0,1,2],[i for i in range(3)if mask&(1<<i)],'exhaustive')
    for n in range(1,7):
        for rep in range(240):
            size=rng.randrange(4,14)
            table=[[rng.randint(-3,3)for _ in range(n)]for _ in range(size)]
            if rep%3:table=[[float(v)*rng.choice([.1,.01,2.,1.])for v in z]for z in table]
            ids=rng.sample(range(size),size-1);good=ids[:rng.randrange(1,4)]
            one(table,ids,good,'fractional')
    # A tie-only win at x=1/2; priority reversal destroys it.
    assert one([[0,0],[1,-1],[-1,1]],[0,1,2],[0],'tie')
    assert not one([[1,-1],[0,0],[-1,1]],[0,1,2],[1],'tie')
    assert one([[1,-1],[0,0],[-1,1]],[0,1,2],[1,2],'alias')
    assert not one([[-1,-1],[0,0]],[0,1],[0],'nonzero')
    assert one([[0.,0.],[0.,5.e-324]],[0,1],[1],'binary')
    assert not one([[-1],[0]],[0,1],[0],'singleton_negative')
    for inp in ([[]],[],[[1],[2,3]],[[True]],[[float('nan')]],[[float('inf')]]):
        try:C.integral(inp)
        except ValueError:count['invalid']+=1
        else:raise AssertionError(inp)
    return dict(route='exact_expert_feasibility',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        solver=sha256(Path(C.__file__).read_bytes()).hexdigest(),cases=count,certificate_sizes=dims,max_pivots=maxstep,
        limits='Exact rationalized finite binary floats; real weights normalized over nonnegative simplex. Not a float-runtime guarantee, trained router, global calibration or model gain.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path);a=p.parse_args()
    result=run()
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)
