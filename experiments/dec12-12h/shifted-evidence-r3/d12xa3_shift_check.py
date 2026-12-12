"""Independent arithmetic-law oracle vs SG4 cuts, feasibility, exchange and weighted minima."""
from collections import Counter
from pathlib import Path
import argparse,itertools,json
from hashlib import sha256
import d12xa3_shift as D
H=lambda p:sha256(p.read_bytes()).hexdigest()
DATA='cd115969eb6ae2727b71b0298182103697d0bea8506bcd61892285cea6516007'

def response(n,E):
    words=[]
    for x in range(1<<n):
        row=[]
        for i,j,u,v,A,c in E:
            a=100+A+(u if (x>>i)&1 else -u)
            b=100+(v if (x>>j)&1 else -v)
            row.append(a-b)
        words.append(row)
    # Masks at every sign pair: changed signed and changed absolute symbols.
    raw=[{}for _ in range(1<<n)]
    for x,a in enumerate(words):
        for y,b in enumerate(words):
            if x==y:continue
            strong=weak=0
            for p,(s,t)in enumerate(zip(a,b)):
                if s!=t:strong|=1<<p
                if abs(s)!=abs(t):weak|=1<<p
            assert weak&~strong==0
            raw[x^y][x]=(strong,weak)
    return raw[1:]

def greedy(costs,support,k):
    U=len(support)-1
    if support[U]<k:return None
    for p in sorted(range(len(costs)),key=lambda j:(-costs[j],j)):
        if support[U^(1<<p)]>=k:U^=1<<p
    return U

def audit(n,E,exception,cnt):
    rules=D.cuts(n,E);pairs=response(n,E)
    req=D.simple_requirements(n,E)
    m=len(E);M=(1<<m)-1;costs=[r[-1]for r in E]
    cnt['graphs']+=1;cnt['ordered_sign_pairs']+=(1<<n)*len(pairs)
    assert len(pairs)==len(rules)
    dist=[];price=[]
    for U in range(1<<m):
        best=m+1
        for row,rule in zip(pairs,rules):
            d,x=D.worst(rule,U)
            strong,weak=row[x]
            assert d==((strong&U)|weak).bit_count()
            assert d==min(((a&U)|b).bit_count()for a,b in row.values())
            best=min(best,d)
        assert (best>=1)==all(U&mask for mask in req)
        dist.append(best)
        price.append(sum(c for p,c in enumerate(costs)if U>>p&1))
    cnt['masks']+=len(dist)
    cnt['all_fixed_flip_distances']+=len(dist)*len(rules)
    cnt['obligations']+=len(req)
    cnt['nominally_unanchored_but_identified']+=int(dist[0]>=1)
    failure=None
    for k in range(1,n+1):
        cnt['targets']+=1
        ok=[U for U,d in enumerate(dist)if d>=k]
        g=greedy(costs,dist,k)
        if not ok:
            assert g is None
            cnt['impossible']+=1;continue
        optimum=min(price[x]for x in ok)
        # Maximal downgrade sets correspond to inclusion-minimal directed sets.
        available={a:sum(1<<p for p in range(m)if a>>p&1 and dist[a^(1<<p)]>=k)for a in ok}
        maximal=[M^a for a,z in available.items()if not z]
        blocked=[(M^a,M^b)for a in ok for b in ok if a.bit_count()>b.bit_count()and not available[a]&~b]
        cnt['feasible']+=1;cnt['exchange_comparisons']+=sum(a.bit_count()>b.bit_count()for a in ok for b in ok)
        if exception and k==2:
            assert ok==[u for u in range(32)if u&7 or (u&24)==24]
            assert g==24 and price[g]==4 and optimum==3
            assert (7,30)in blocked and set(maximal)=={7,30,29,27}
            assert dist[0]==1 and D.distance(n,E,0)[0]==1
            failure=dict(mask_greedy=g,price_greedy=price[g],best_price=optimum,
                minimum_directed_masks=[i for i in ok if price[i]==optimum],
                maximal_downgrades=maximal,exchange_failures=blocked,distances=dist,
                baseline_witness=D.distance(n,E,0))
        else:
            assert not blocked and len({z.bit_count()for z in maximal})==1 and price[g]==optimum
    return failure

def run(inp):
    assert H(inp)==DATA
    counts=Counter();extra=Counter();failure=None
    for line in inp.read_bytes().splitlines():
        kind,n,E=json.loads(line);E=tuple(map(tuple,E))
        if kind=='failure':
            assert failure is None;failure=audit(n,E,True,extra)
        else:
            assert kind=='profiles'and len(E)<=4 and n<=4
            audit(n,E,False,counts)
    assert failure and counts['graphs']==24687 and extra['graphs']==1
    return dict(profiles=counts,extra=extra,obstruction=failure)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');p.add_argument('--input',type=Path);a=p.parse_args()
    res=run(a.input or a.out.with_name('d12xa3-shift-data.jsonl'))
    a.out.write_text(json.dumps(dict(route='SG4 all sign-pair arithmetic law, membership and exchange',source_sha=H(Path(__file__)),core=H(Path(D.__file__)),input_sha=DATA,**res),sort_keys=True,indent=1))
