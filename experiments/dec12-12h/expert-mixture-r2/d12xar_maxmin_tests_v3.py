"""Independent exhaustive 2-D game oracle and deterministic checks."""
from pathlib import Path
from fractions import Fraction as Q
from itertools import product,combinations
from hashlib import sha256
from collections import Counter
import json,argparse,random
import d12xar_maxmin_v3 as M
def oracle(rows):
    lines=[(a-b,b)for a,b in rows]
    points={Q(0),Q(1)}
    for (a,b),(c,d)in combinations(lines,2):
        if a!=c and 0<=Q(d-b,a-c)<=1:points.add(Q(d-b,a-c))
    return max(min(a*x+b for a,b in lines)for x in points)
def run():
    sizes=Counter();gaps=Counter();rng=random.Random(61792);pivots=0
    def one(rows):
        nonlocal pivots
        game={j+11:r for j,r in enumerate(rows)}
        q,rec=M.optimum(game)
        y=rec['y'];w=rec['w']
        assert min(w)>=0 and min(y.values())>0
        assert all(sum(Q(v,sum(w))*r[i]for i,v in enumerate(w))>=q for r in rows)
        assert all(sum(Q(v,sum(y.values()))*game[j][i]for j,v in y.items())<=q for i in range(len(w)))
        if len(w)==2:assert oracle(rows)==q
        gaps['negative'if q<0 else'positive'if q>0 else'tie']+=1
        sizes[len(y)]+=1;pivots=max(pivots,rec['steps'])
    for v in product(range(-2,3),repeat=6):one([v[:2],v[2:4],v[4:]])
    for n in range(1,7):
        for r in range(72):
            one([[rng.randrange(-32,32)<<(rng.randrange(120)if r%2 else 0)for _ in range(n)]for j in range(9)])
    assert M.optimum({0:(3,-2),1:(-2,3)})[0]==Q(1,2)
    assert M.optimum({0:(1,-1),1:(-1,1)})[0]==0
    assert M.optimum({0:(-2,)})[0]==-2
    return dict(route='margin_game_certifier',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
     solver=sha256(Path(M.__file__).read_bytes()).hexdigest(),exhaustive=5**6,random=432,support=sizes,sign=gaps,max_pivots=pivots)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path);a=p.parse_args()
    res=run()
    with a.out.open('x')as f:json.dump(res,f,sort_keys=True,indent=2)
