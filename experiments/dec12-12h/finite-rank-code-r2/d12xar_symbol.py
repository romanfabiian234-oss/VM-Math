"""Role-aware error correcting symbols for concrete signed input worlds.
Codes depend on the exact 3-slot catalog, not on natural training outcomes.
"""
from itertools import permutations,combinations
from collections import Counter
from pathlib import Path
import json,argparse,hashlib
import d12xar_orbit_distance as D
E=D.E
TRIPLES=((-2,0,1),(-1,0,2),(0,1,2))
CANDIDATES=tuple(x for t in TRIPLES for x in permutations(t))
def build():
    reps={}
    for p in E.plans():reps.setdefault(E.key(p),p)
    ordered=list(reps.values())
    table=[[D.tag(p,x,'rank')for p in ordered]for x in CANDIDATES]
    return ordered,table

def hamming(a,b):
    return sum(x!=y for x,y in zip(a,b,strict=True))
def run():
    ordered,table=build()
    d1=D.solve(CANDIDATES,table,1);d3=D.solve(CANDIDATES,table,3)
    index=[CANDIDATES.index(x)for x in d3['witness']]
    matrix=list(zip(*(table[j]for j in index)))
    assert len(ordered)==80==len(set(matrix))
    # All possible one-coordinate substitutions from its observed alphabet,
    # plus one extra unknown symbol, must have a unique nearest word.
    counted=0
    for j,row in enumerate(matrix):
        for slot,ix in enumerate(index):
            for label in (set(table[ix])|{('unseen',)})-{row[slot]}:
                damaged=row[:slot]+(label,)+row[slot+1:]
                assert hamming(damaged,row)==1
                assert all(hamming(damaged,c)>1 for k,c in enumerate(matrix)if k!=j)
                counted+=1
    # Any unobserved symbol in a given coordinate has the same mismatch
    # contribution against the full codebook.
    full=list(zip(*table))
    schema=dict(inputs=d3['witness'],words=matrix,representatives=ordered)
    canon=json.dumps(schema,separators=(',',':'),sort_keys=True)
    return dict(route='role_symbol_correction',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       codebook_sha256=hashlib.sha256(canon.encode()).hexdigest(),alphabet_sizes=[len(set(table[j]))for j in index],
       n=len(ordered),candidates=CANDIDATES,raw_distance=Counter(hamming(a,b)for a,b in combinations(full,2)),
       compact_distance=Counter(hamming(a,b)for a,b in combinations(matrix,2)),
       separating=d1,one_error_correcting=d3,single_faults_verified=counted,
       limits='Optimal subset size restricted to permutations of three named signed triples (18 ordered worlds), not global. Observed alphabets only; out-of-alphabet substitutions all count as a mismatch. No assertion about neural error independence.')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--threads',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    data=run()
    with a.out.open('x')as f:json.dump(data,f,indent=2,sort_keys=True)
if __name__=='__main__':main()
