"""SG4: deterministic finite collision profiles for unequal centers.
All arithmetic instances are invented; no hidden data, labels, fit or benchmark.
"""
from pathlib import Path
from itertools import combinations,product
from hashlib import sha256
import json,platform,argparse
H=lambda p:sha256(p.read_bytes()).hexdigest()
TYPES=(0,2,-2,5,-5,7)
LOCK=dict(scope='simple unordered graph, signs per vertex, ordered endpoint coefficients 0<v<u; A is known left-minus-right center shift, common reference +100. All sign vectors possible. No semantics or calibration.',
    data='All labeled n=2..4 masks through four edges, lex edges with u=5,v=2, A in 0,2,-2,5,-5,7 representing all six collision types. Additional explicit n=4,m=5,k=2 weighted failure. Separate raw answers not needed, regenerated arithmetically.',
    verification='All sign pairs by response law, all upgrade masks and every flip set, all distance thresholds 1..n. Check maximal downgrade sizes and augmentation directly. Compare k1 component characterization. Price order expensive first, lower edge index first at ties. No continuous optimization or learning.')
def rows():
    for n in (2,3,4):
        pairs=tuple(combinations(range(n),2))
        for m in range(min(4,len(pairs))+1):
            for sub in combinations(pairs,m):
                for shifts in product(TYPES,repeat=m):
                    yield ['profiles',n,[(i,j,5,2,a,1+((13*i+5*j+3*a)%9))for (i,j),a in zip(sub,shifts)]]
    yield ['failure',4,[(0,1,5,2,0,3),(0,2,5,2,0,3),(1,2,5,2,0,3),(0,3,5,2,2,2),(1,3,5,2,-2,2)]]
def records():
    for row in rows():yield json.dumps(row,separators=(',',':')).encode('ascii')+b'\n'
def check(out):
    path=out.with_suffix('.jsonl')
    with path.open('xb')as f:
        for b in records():f.write(b)
    count=0
    with path.open('rb')as f:
        for b in records():
            assert f.readline()==b;count+=1
        assert f.read()==b''
    return dict(route='SG4 unequal-center finite envelope; byte replay',source_sha=H(Path(__file__)),cases=count,bytes=path.stat().st_size,dataset=H(path),python=platform.python_version(),lock=LOCK)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');a=p.parse_args()
    a.out.write_text(json.dumps(check(a.out),sort_keys=True,indent=1))
