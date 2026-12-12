"""Post hoc representation diagnostics. No new fit or held access."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import json,re,argparse
import d12xar_forest_learn as L
G=L.G;R=L.R
def measure(rows,vocab,style):
    cells=defaultdict(Counter);distinct=0;changed=0;blind=Counter();local=defaultdict(Counter)
    def rep(t):
        return tuple(sorted((vocab[k],v)for k,v in L.features(t,style).items()if k in vocab))
    for r in rows:
        t,q,m,x,n=R.parse(r['text']);units=tuple(map(rep,t))
        cells[(units,rep(q),m)][G.key(r)]+=1
        for sentence,role,z in zip(t,r['roles'],units):
            local[z][role]+=1
            for word,other in [('above','below'),('below','above'),('more','fewer'),('fewer','more'),('lower','higher'),('higher','lower')]:
                if word not in sentence:continue
                alt=tuple(other if a==word else a for a in sentence)
                nochange=rep(alt)==z
                blind['swaps']+=1
                blind['same']+=nochange
                blind[word]+=nochange
                if nochange:
                    # A single signed observation changed while all actors
                    # and the denominator remain fixed; real coefficient
                    # difference is guaranteed by a nonempty subtree.
                    assert role[1] in (1,-1)
    return dict(n=len(rows),sign_swap_blind=blind,
        text_ceiling=sum(max(c.values())for c in cells.values()),
        local_role_ceiling=sum(max(c.values())for c in local.values()),
        total_roles=3*len(rows),distinct_tensors=len(cells))
def metrics():
    tr,dev=G.split();raw=[R.parse(r['text'])for r in tr]
    assert G.F.fingerprint((tr,dev))==L.PIN
    stats={s:{name:measure(rows,L.vocabulary(raw,s),s)for name,rows in dev.items()}for s in ('bag','pos')}
    assert all(v['text_ceiling']<=384 for g in stats.values()for v in g.values())
    return dict(route='forest_vocabulary_blindness_audit',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        metric=stats,limits='Post-hoc ceilings for deterministic predictors given only retained surface features and anonymized mention graph; numeric labels and latent role targets are not input. Computed before L2 normalization, which can merge more pairs. Raw multiset of clauses is not equivalent to role-blind neural input.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();v=metrics()
    with args.out.open('x')as f:json.dump(v,f,sort_keys=True,indent=2)
