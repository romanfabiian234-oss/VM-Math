"""DG3: deterministic instances for a typed evidence-design audit. Standard library only."""
from itertools import combinations,product
from pathlib import Path
from hashlib import sha256
import argparse,json,platform
H=lambda p:sha256(p.read_bytes()).hexdigest()
LOCK=dict(roles='One unknown sign per vertex, common center 100 plus sign times stated positive distinct offsets. Edge direction i then j. Fixed independent signs, all sign vectors possible. No natural input.',
          answers='Either abs(s_i u − s_j v) or a single directed signed response s_i u − s_j v replacing it. Under u>v>0, directed symbol reveals both endpoint signs. One error can change that entire response including both signs.',
          graph='All labeled simple undirected graphs n2..5, lex endpoint list ascending index bitmask. Check k1..n. Cost integer, ascending-index tie rule. Additional two K4 and bridge k3, complete K5 k4.',
          search='No performance trial. For every graph and k verify optimal directed cost or impossibility, all directed subsets against all nonempty sign flip sets; graph capacities derived not learned. No choice adaptive to responses.',
          channel='Bridge k3 all true signs with either ≤1 replacement or ≤2 erasures. Complete k4 all signs, ≤1 replacement and ≤1 erasure. Replacement controls flip either/both endpoint signs or use an impossible integer, applied to a logical answer. Keep duplicates as controls, not additional evidence. k=e*2+r+1.',
          claim='Worst case for the stated absolute/directed pair contract only. No natural labels, semantic identification, transfer accuracy, average error, real interventions or fitting.')
def edge(i,j,c):
    return (i,j,31+((7*i+13*j)%16),1+((i+11*j)%13),c)
def graph_rows():
    for n in range(2,6):
        pairs=list(combinations(range(n),2))
        for b in range(1<<len(pairs)):
            yield ('small',n,b,[edge(i,j,(13*q+7*i+5*j+3*b)%17) for q,(i,j)in enumerate(pairs)if (b>>q)&1])
    left=list(combinations(range(4),2));right=list(combinations(range(4,8),2))
    pairs=left+[(3,4)]+right
    costs=[1,2,3,4,5,6,20,7,8,9,10,11,12]
    yield ('bridge',8,3,[edge(i,j,c)for (i,j),c in zip(pairs,costs)])
    yield ('mixed',5,4,[edge(i,j,c)for (i,j),c in zip(combinations(range(5),2),(14,7,1,19,3,6,0,3,11,21))])
def channel_rows():
    # Scripts, not labels: mutation at one coordinate, after a design is fixed.
    for name,n,m,limits in [('bridge',8,13,[(1,0),(0,2)]),('mixed',5,10,[(1,1)])]:
        for e,r in limits:
            for signs in product((-1,1),repeat=n):
                for q in range(r+1):
                    for omit in combinations(range(m),q):
                        yield [name,e,r,signs,omit,-1,0]
                        if e:
                            for j in range(m):
                                if j not in omit:
                                    for kind in range(1,5):yield [name,e,r,signs,omit,j,kind]
def records(gen):
    for row in gen():yield json.dumps(row,separators=(',',':')).encode('ascii')+b'\n'
def generate(out):
    files={}
    for name,gen in [('graphs',graph_rows),('channel',channel_rows)]:
        p=out.with_suffix('.'+name+'.jsonl')
        with p.open('xb')as f:
            for b in records(gen):f.write(b)
        count=0
        with p.open('rb')as f:
            for b in records(gen):
                assert b==f.readline();count+=1
            assert f.read()==b''
        files[name]=dict(rows=count,bytes=p.stat().st_size,sha=H(p))
    return dict(route='DG3 fixed public-safe typed evidence family; no forecasts',source_sha=H(Path(__file__)),python=platform.python_version(),protocol=LOCK,files=files)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads');a=p.parse_args()
    a.out.write_text(json.dumps(generate(a.out),sort_keys=True,indent=1))
