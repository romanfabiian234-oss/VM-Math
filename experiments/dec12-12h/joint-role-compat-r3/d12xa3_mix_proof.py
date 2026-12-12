"""Minimal cross-omission witness, independent of RC1 code, SCCs and inference routines."""
import itertools,hashlib,argparse,json
from pathlib import Path
from collections import Counter
SIGNS=(-1,1)
PAIRS=tuple(itertools.product(SIGNS,repeat=2))
STATES=tuple(itertools.product(SIGNS,repeat=3))

def cart(s):
    return {(x,y)for x,_ in s for _,y in s}

def numeric(s,u=1,v=1,A=1):
    return {abs(A+u*x-v*y)for x,y in s}

def inspect(P,Q):
    # Any two binary truth tables, including ones the arithmetic family need not realize.
    L={x for x,j in P};R={y for j,y in Q}
    clean={(x,y)for x,j,y in STATES if (x,j)in P and (j,y)in Q}
    omit_left={(x,y)for x,j,y in STATES if (j,y)in Q}
    omit_right={(x,y)for x,j,y in STATES if (x,j)in P}
    exact={(x,y)for x,j,y in STATES if int((x,j)not in P)+int((j,y)not in Q)<=1}
    within=cart(clean)|cart(omit_left)|cart(omit_right)
    full=cart(exact)
    assert exact==within==set(itertools.product(L,SIGNS))|set(itertools.product(SIGNS,R))
    assert (full!=exact)==(len(L)==len(R)==1)
    if full!=exact:assert len(exact)==3 and len(full)==4
    certain_lost=len(numeric(exact))==1 and len(numeric(full))>1
    assert certain_lost==(L=={-1} and R=={1})
    return exact,clean,full,certain_lost

def run():
    tables=[{p for idx,p in enumerate(PAIRS)if mask>>idx&1}for mask in range(16)]
    out=Counter()
    for P in tables:
        # One observed answer and one allowed error leave every assignment possible.
        assert all(sum([int(z not in P)])<=1 for z in PAIRS)
        out['single_tables']+=1
        for Q in tables:
            S,C,F,loss=inspect(P,Q)
            out['table_pairs']+=1
            out['strict_mixing']+=int(F!=S)
            out['strict_clean']+=int(F!=S and bool(C))
            out['loses_shifted_certainty']+=int(loss)
            out['loses_shifted_clean']+=int(loss and bool(C))
    assert tuple(out[k]for k in ('table_pairs','strict_mixing','strict_clean','loses_shifted_certainty','loses_shifted_clean'))==(256,36,28,9,7)
    examples=[]
    # Actual ordered directed values with shared positive signs at vertices 1 and 2.
    for a in (3,2):
        P={(i,j)for i,j in PAIRS if a*i-j==-a-1}
        Q={(j,k)for j,k in PAIRS if a*j-k==a-1}
        S,C,F,loss=inspect(P,Q)
        assert P=={(-1,1)} and Q=={(1,1)} and C=={(-1,1)} and loss
        assert S==set(PAIRS)-{(1,-1)} and numeric(S)=={1}and numeric(F)=={1,3}
        assert numeric({(j,i)for i,j in S})=={1,3}
        examples.append(dict(weights=[a,1],observations=[-a-1,a-1],support=sorted(S)))
    # Exhaust a small regression grid, not a proof for arbitrary coefficients.
    for u,v,A in itertools.product(range(6),range(6),range(-7,8)):
        for missing in PAIRS:
            S=set(PAIRS)-{missing}
            actual=len(numeric(S,u,v,A))==1 and len(numeric(PAIRS,u,v,A))>1
            expected=u==v and u>0 and ((A==u and missing==(1,-1)) or (A==-u and missing==(-1,1)))
            assert actual==expected
            out['numeric_controls']+=1
    return dict(counts=out,typed=examples)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');a=p.parse_args()
    a.out.write_text(json.dumps(dict(route='independent two-relation truth tables and minimal typed proof controls',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),**run()),sort_keys=True,indent=1))
