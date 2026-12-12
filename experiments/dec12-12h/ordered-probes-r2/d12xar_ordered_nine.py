"""Exact finite verification for the signed eight-query impossibility proof. See SIGNED.md."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import d12xar_ordered_eight as E
from itertools import product,permutations,combinations
import argparse,json
def masks():
    # Same loop as E.run, yielding every survivor for the final argument.
    for a in E.counts():
        for B,R in E.profiles(a):
            aa,bb,cc=[E.blocks(B[i],R[i],B[j],R[j])for i,j in E.cycle]
            for x in aa:
                ylist=[y for y in bb if E.compatible(x,y,B[1])]
                zlist=[z for z in cc if E.compatible(z,x,B[0])]
                for y,z in product(ylist,zlist):
                    if E.compatible(y,z,B[2])and E.transitive(x,y,z):
                        P={}
                        for (i,j),(u,v)in zip(E.cycle,(x,y,z)):
                            P[i,j]=u;P[j,i]=v
                        yield B,R,P
def certificate(B,R,P):
    # Variable relabeling places a singleton reciprocal first.
    i,j,k=0,1,2
    assert R[i].bit_count()==1 and P[j,i].bit_count()==P[k,i].bit_count()==3
    classes=Counter()
    for h in range(8):
        r={a for a in E.I if R[a]>>h&1}
        b={a for a in E.I if B[a]>>h&1}
        edges={(a,c)for a,c in P if P[a,c]>>h&1}
        if not r:
            # All nonzero. Exactly one mutual pair and no other arrows.
            assert b==set(E.I) and len(edges)==2
            u,v=next(iter(edges));assert (v,u)in edges
            if i in (u,v):classes['equal_numerator']+=1
            else:classes['equal_others']+=1
        elif i in r:
            assert r=={i}and (j,k)in edges and (k,j)in edges
            classes['singleton']+=1
        else:
            assert len(r)==1
            m,=r;v,=set(E.I)-{m,i}
            assert (v,m)in edges and (i,m)in edges
            assert len(edges)==3 and ((i,v)in edges)^((v,i)in edges)
            # Nonzero m: |x_m| >= |x_i*x_v| and strictly larger than
            # the larger factor. Zero m: if v|i, Pvi has weight 3
            # and cannot contain any coordinate with x_m=0.
            assert P[v,i].bit_count()==3
            classes['chain']+=1
    expected=dict(equal_numerator=2,equal_others=1,singleton=1,chain=4)
    assert classes==expected
    # D: x0/(x1-x2) and S: x0/(x1+x2) combined domain weight.
    # See SIGNED.md for the argument linking necessary flags to these bounds.
    maximum=classes['equal_numerator']+classes['singleton']
    minimum=3+3-R[i].bit_count() # D vs reversed D, S vs R0
    assert maximum==3 and minimum==5 and maximum<minimum
    return classes
def run():
    assert sha256(Path(E.__file__).read_bytes()).hexdigest()=='67804203b3754bfc426dfe73009ca8251176a76e784001a26b4745020173f930'
    stats=E.run()
    words=[];profiles=Counter()
    for B,R,P in masks():
        c=certificate(B,R,P);profiles[tuple(sorted(c.items()))]+=1
        words.append([*B,*R,*(P[i,j]for i,j in permutations(E.I,2))])
    assert len(profiles)==1 and len(words)==len(set(map(tuple,words)))==stats['necessary_patterns']==24
    assert stats['counts']==dict(count_triples=9,profiles=15,all_edges_nonempty=9,all_pairs=23284)
    return dict(route='signed-eight-exclusion',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
      input_sha=sha256(Path(E.__file__).read_bytes()).hexdigest(),counts=stats['counts'],
      survivors_before_additive=len(words),word_order='B0 B1 B2 R0 R1 R2 P01 P02 P10 P12 P20 P21; bits lsb first',
      masks=sorted(words),profile=dict(next(iter(profiles))),necessary_additive_support=5,
      upper_additive_support=3,feasible=0,scope='fixed signed three-slot exact-integer grammar; single-symbol correction; no adaptive claim')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path);a.add_argument('--threads');args=a.parse_args()
    r=run()
    if args.out:
        with args.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=1)
    else:print(json.dumps(r,sort_keys=True))

