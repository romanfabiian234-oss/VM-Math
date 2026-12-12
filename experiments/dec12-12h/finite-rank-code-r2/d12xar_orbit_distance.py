"""Finite certificates for error-correcting semantic labels. No model training."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction
from itertools import combinations,combinations_with_replacement,permutations
import argparse,json,operator
import d12xar_orbit_code as Q
E=Q.E
def evaluate(p,ns):
    i,j,k,u,v=p
    actions=operator.add,operator.sub,operator.mul,operator.truediv
    try:
        a,b,c=map(Fraction,(ns[i],ns[j],ns[k]))
        z=actions[u](a,b)
        if z.denominator!=1:return None
        r=actions[v](z,c) if v<4 else actions[{4:1,5:3}[v]](c,z)
        if r.denominator==1:return r.numerator
    except ZeroDivisionError:pass
    return None

def tag(p,x,mode):
    y=evaluate(p,x)
    assert y==Q.value(p,x)
    if y is None:return (-2,)
    sign=(y>0)-(y<0)
    if mode=='sign':return (sign,)
    if mode=='rank':return (sign,len([z for z in x if z<y]),x.count(y))
    raise ValueError(mode)

def solve(worlds,rows,d):
    # Each coordinate is a whole histogram over six role assignments.
    pairs=list(combinations(range(len(rows[0])),2))
    masks=[sum(1<<i for i,(a,b)in enumerate(pairs)if row[a]!=row[b])for row in rows]
    all_diff=(1<<len(pairs))-1
    visited=0
    # Maintain bitsets of pairs still lacking >=t separations. Dual
    # representation: have[t] marks pairs with at least t present.
    for size in range(d,len(worlds)+1):
        for choice in combinations(range(len(worlds)),size):
            visited+=1
            have=[all_diff]+[0]*d
            for j in choice:
                for r in range(d,0,-1):have[r]|=have[r-1]&masks[j]
            if have[d]==all_diff:
                vectors=list(zip(*(rows[j]for j in choice)))
                dist=min(sum(x!=y for x,y in zip(vectors[i],vectors[j]))for i,j in pairs)
                assert dist>=d
                return dict(minimum_worlds=size,required=d,witness=[worlds[j]for j in choice],
                    tested=visited,minimum_distance=dist)
    raise AssertionError('no code')
def run():
    worlds=list(combinations_with_replacement(range(-2,3),3))
    groups=Q.bank()
    proof={};full={}
    for kind in ['rank','sign']:
        table=[]
        for x in worlds:
            row=[]
            for group in groups:
                trials={tuple(sorted(tag(p,xx,kind)for xx in permutations(x)))for p in group}
                assert len(trials)==1
                row.append(next(iter(trials)))
            table.append(row)
        proof[kind]=[solve(worlds,table,d)for d in (1,3)]
        functions={}
        for p in E.plans():functions.setdefault(E.key(p),p)
        ordering=list(functions.values())
        atom=[]
        for x in worlds:
            ordered=[tuple(tag(p,q,kind)for q in permutations(x))for p in ordering]
            atom.append(ordered)
        single=max(range(len(worlds)),key=lambda i:len(set(atom[i])))
        full[kind]=dict(n=len(functions),single_world=worlds[single],distinguished=len(set(atom[single])),
            union=len(set(zip(*atom))),single_ordered=[solve(worlds,atom,d)for d in (1,3)]
            if len(set(zip(*atom)))==len(functions) else [])
    return dict(route='minimum_signed_rank_certificate',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
       base=sha256(Path(Q.__file__).read_bytes()).hexdigest(),worlds=len(worlds),symbols=proof,ordered=full,
       constraints='Exhaustive increasing subset size, lexicographically first sufficient witness, distinct unordered inputs in [-2,2]^3, full permutations of each input, alphabet sign/undefined with optional rank and frequency; minimum only in this dictionary. No generalization or accuracy claim.')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    data=run()
    with a.out.open('x') as f:json.dump(data,f,indent=2,sort_keys=True)
if __name__=='__main__':main()
