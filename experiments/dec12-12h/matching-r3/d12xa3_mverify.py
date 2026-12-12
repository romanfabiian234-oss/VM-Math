"""Exact primal/dual audit and independent exhaustive dyadic reference."""
import argparse,math,json,sys,itertools
from pathlib import Path
from fractions import Fraction
import d12xa3_matching as X
import d12xa3_mdata as G
assert G.H(Path(G.__file__))=='3ffa940c40eab1416c28f9c9acf5b897aca9ce53fd1cdb552941a7e169475eb6'
INPUT='213f88313ccb9601edca823ecb5c95e673019b6e8a8dc2190f951c04859eb51d'
SMALL='f3485d570f282f3d7afe0062ffc3d3a929ef38abd849ee3a3f91ef85f562fc57'
def verify(case):
    x,s,z=case
    g,(slots,u,v)=X.action(x,s,z,certificate=True)
    E=len(z);S=len(z[0]);n=len(x);R=len(s)-1
    assert len(slots)==len(u)==R and (len(v)==E if R else not v)
    assert len(set(slots))==R and set(range(n,n+R))<=set(g)
    assert all(0<=j<E for j in slots)and all(j<=0 for j in v)
    opts=[];values=list(x)
    for a,k,b,c in s:
        opts.extend([[j for j,y in enumerate(values) if y==val]for val in (a,b)])
        values.append(c)
    for j,a in enumerate(g):assert a in opts[j]
    # Recompute edge objective with exact rational arithmetic; allow forbidden
    # edges nowhere in the dual feasible graph. Check strong duality on returned graph.
    ratios=[[Fraction(z[t][j])for j in row] for t,row in enumerate(opts)]
    scale=max(q.denominator for row in ratios for q in row)
    base=2**((S-1).bit_length())
    rows=[{j:int(q*scale)*base**E+(S-1-j)*base**(E-1-t) for q,j in zip(row,opts[t])}for t,row in enumerate(ratios)]
    optimality=sum(u)+sum(v);best=[max(d.values())for d in rows]
    assert sum(best[t]-r[j]for t,(r,j)in enumerate(zip(rows,g)))==optimality
    for k,t in enumerate(slots):
        assert g[t]==k+n and best[t]-rows[t][k+n]==u[k]+v[t]
    assert all(u[j-n]+v[t]<=best[t]-q for t,r in enumerate(rows)for j,q in r.items()if j>=n)
    assert all(p==0 for t,p in enumerate(v)if t not in slots)
    return max(abs(q).bit_length() for r in rows for q in r.values()),g

def controls():
    tiny=math.ldexp(1.,-1074);huge=sys.float_info.max
    s=((1,2,1,1),)*2;x=(1,1,1)
    z=((0.,2.**-54,0.,0.),(1.,)*4,(0.,)*4,(0.,)*4)
    assert verify((x,s,z))[1]==(1,0,0,3)
    assert z[0][1]+1.==1. # a strict real gap hidden by one rounded addition
    edge=((huge,tiny,-huge,-tiny),(-huge,)*4,(tiny,tiny,tiny,0.),(-tiny,)*4)
    bits,w=verify((x,s,edge))
    assert w==X.exact_dp(x,s,edge)==(0,0,0,3)
    assert verify((x,s[:1],((0.,)*3,)*2))[1]==(0,0)
    bad=[(x,s,((v,)+z[0][1:],)+z[1:])for v in (None,1,True,math.nan,math.inf,-math.inf)]
    bad.extend([(x,s,(z[0][:3],)+z[1:]),(x,s,list(z)),(x,s,z[:-1]),((True,1,1),s,z),
        (x,((1,3,0,0),s[-1]),z),(x,((1,0,1,2),(1,2,1,1)),z),
        (x,((1,0,1,2),(1,3,2,0)),z),(x,s,(z[0][:3]+(math.nan,),)+z[1:])])
    for f in (X.action,X.exact_dp):
        for a in bad:
            try:f(*a)
            except ValueError:pass
            else:raise AssertionError('invalid accepted')
    return dict(bad=len(bad),solver_refusals=2*len(bad),tiny_ulp_winner=[1,0,0,3],extreme_score_bits=bits)

def small(path):
    assert G.H(path)==SMALL
    count=graphs=ties=0
    for i,line in enumerate(path.read_bytes().splitlines()):
        x,s,worlds,labels=json.loads(line);n=len(x);E=len(s)*2
        z=tuple(tuple((((i+1)*(t+1)*(j+1))%5-2)*2.**(-((i+t+j)%4)) for j in range(n+len(s)-1)) for t in range(E))
        a=tuple(x),tuple(map(tuple,s)),z
        val=[sum(int(z[t][j]*8)for t,j in enumerate(row))for row in worlds]
        win=val.index(max(val))
        assert X.action(*a)==X.exact_dp(*a)==tuple(worlds[win])
        count+=1;graphs+=len(worlds);ties+=int(val.count(max(val))>1)
    return dict(rows=count,graphs=graphs,ties=ties)

def check(inp):
    assert G.H(inp)==INPUT
    count=paired=width=0
    for line in inp.read_bytes().splitlines():
        (m,layout,kind,i),a=G.frame(line)
        bits,q=verify(a);count+=1;width=max(width,bits)
        if m<=10:
            assert q==X.exact_dp(*a)
            paired+=1
    return dict(certificates=count,dp_checks=paired,max_coded_edge_bits=width)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int);p.add_argument('--small',type=Path);p.add_argument('--input',type=Path);a=p.parse_args()
    d=dict(route='MA3 before timing: finite primal-dual certificates and all small ties',source_sha=G.H(Path(__file__)),core=G.H(Path(X.__file__)),inputs=[INPUT,SMALL],controls=controls(),small=small(a.small or a.out.with_name('d12xa3-material.labeled.jsonl')),full=check(a.input or a.out.with_name('d12xa3-mdata.jsonl')))
    a.out.write_text(json.dumps(d,sort_keys=True,indent=1))
