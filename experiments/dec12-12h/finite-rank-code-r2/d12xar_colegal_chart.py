"""Exact masked-score stress test. Given a fixed legal-path ordering, test
semantic stability over all distinct positive physical assignments for
which the reference signed integer function is defined, not over all
physically possible story worlds.

For each challenger domain which can coincide with gold pick one common
legal witness. If a better wrong path can ever occur it wins or is beaten
by another wrong path at that witness, since the highest-scored path in
the gold equivalence class is fixed wherever gold is legal. A masked
argmax therefore needs only domain-pair coverage, not every magnitude.
The argument does NOT extend to legality-dependent rescaling of logits
or to multi-row softmax probability averaging.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from itertools import permutations
import json,argparse
import d12xar_colegal_proof as D
import d12xar_chart_check_v2 as V
W=V.modules();np=W.np;C=W.C;B=W.B;P=W.P;U=W.U;torch=W.torch;E=D.E
def setup():
    import d12a_projection_runtime as API
    dom,found,bad,unknown=D.classify()
    assert not unknown and len(dom)==31 and len(found)==433 and len(bad)==63
    worlds=sorted(set(found.values()))
    progs=B.lattice(3);assert tuple(progs)==E.plans(3)
    fam=[E.key(p)for p in progs];domain=[dom.index(E.domain_key(p))for p in progs]
    valid=[];results=[]
    for x in worlds:
        values,ok=API.execute_all(x)
        for i,p in enumerate(progs):
            witness=D.C.Q.value(p,x)
            assert ok[i]==(witness is not None)
            if ok[i]:assert values[i]==witness
        valid.append(ok);results.append(values)
    matrix=np.stack(valid);numbers=np.stack(results)
    # Every co-legal domain pair must be represented also at the path level.
    common=np.asarray([[tuple(sorted((a,b)))in found for a in domain]for b in domain])
    assert np.array_equal(matrix.T.astype(np.int64)@matrix>0,common)
    return progs,fam,worlds,matrix,numbers,common

def certify(payload,original,gold,z):
    progs,family,worlds,legal,values,common=payload
    gid=progs.index(gold)
    assert len(set(original))==3 and min(original)>0 and np.isfinite(z).all()
    assert D.C.Q.value(gold,original)is not None
    key=family[gid]
    winner=U.decode(original,z[None,:])[0]
    correct=E.key(winner)==key
    # The same deterministic first-argmax tie policy as primary U.decode.
    first=int(np.where(common[gid],z,-np.inf).argmax())
    robust=family[first]==key
    free=family[z.argmax()]==key
    visible=legal[:,gid]
    choices=np.where(legal,z[None,:],-np.inf).argmax(1)
    bad=[i for i,j in enumerate(choices)if visible[i]and family[j]!=key]
    assert robust==(not bad)
    assert not free or robust
    assert not robust or correct
    shortcut=correct and not robust
    counts=Counter(n=1,original=correct,certified=robust,unmasked_exact=free,
        fragile=shortcut,protected_by_disjointness=robust and not free)
    witness=None
    if bad:
        # Use a real numeric separator where available, else report only
        # that the chosen partial-integer functions are unequal.
        different=[i for i in bad if values[i,choices[i]]!=values[i,gid]]
        i=(different or bad)[0]
        x=worlds[i];j=choices[i]
        p,y=U.decode(x,z[None,:])
        assert p==progs[j]and family[j]!=key and y==values[i,j]
        assert D.C.Q.value(gold,x)==values[i,gid]
        witness=[*x,int(j),int(y),int(values[i,gid])]
        kind='numeric'if different else 'domain_only'if E.rational_key(p)==E.rational_key(gold)else 'equal_here'
        counts['counterexample_'+kind]+=1
        if shortcut:counts['fragile_'+kind]+=1
    return counts,witness

def chart(view,geom,pair,nets):
    held=C.primary([(t,None,x,None,None)for t,x in view],None,supervised=False)
    lower=[U.standard(z)+U.standard(P.pair_score(pair,t))for z,(t,x)in zip(P.predict(geom['typed'],view,'typed'),view)]
    logits=[C.scores(net,held)for net in nets]
    raw=np.stack(logits)
    base=np.asarray(lower)
    per_seed=np.stack([base+np.stack([U.standard(v)for v in seed])for seed in logits])
    full=base+np.stack([U.standard(v)for v in raw.mean(0)])
    return {'typed':base,'primary':full,**{str(s):d for s,d in zip(C.SEEDS,per_seed)}}

def run(src,progress=lambda h:None,save=lambda k,bank:None):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    payload=setup();T,A,L=U.read(src);f,g,_=U.groups(T,A)
    totals=defaultdict(Counter);folds=[];history=[];scope=Counter()
    for k in range(3):
        tr=[r for r,j in zip(T,f)if k!=j];aux=[r for r,j in zip(A,g)if k!=j]
        rows=[r for r in tr if r[4]is None];test=[r for r,j in zip(T,f)if j==k and r[4]is None]
        assert not {r[0]for r in tr+aux}&{r[0]for r in test}
        selected=[r for r in test if len(r[2])==3 and min(r[2])>0 and len(set(r[2]))==3]
        scope.update(total=len(test),eligible=len(selected),extra_slots=sum(len(r[2])>3 for r in test))
        main,_=W.prepare(rows,L);support=C.pack(aux,L)
        geom,pair,_=P.train_models(tr,aux,L,arms=('typed',))
        nets=[]
        for seed in C.SEEDS:
            net,path=W.fit(seed,main,support,'alternate');nets.append(net)
            history.append([k,seed,B.fingerprint(path)]);progress(history)
        view=[(r[0],r[2])for r in selected]
        out=chart(view,geom,pair,nets)
        swapped=chart([(t,(3,1,2))for t,ns in view],geom,pair,nets)
        assert all(np.array_equal(out[a],swapped[a])for a in out)
        counts=defaultdict(Counter);proof=[]
        for i,(t,p,x,y,_)in enumerate(selected):
            assert D.C.Q.value(p,x)==y
            for name,z in out.items():
                c,w=certify(payload,x,p,z[i]);counts[name]+=c;totals[name]+=c
                if name=='primary':proof.append(w)
        blob={'scores':out['primary'],'reference':np.asarray([r[1]for r in selected],dtype=np.int64),
            'inputs':np.asarray([r[2]for r in selected],dtype=np.int64)}
        cache=save(k,blob)
        folds.append(dict(stat=dict(counts),witness_hash=B.fingerprint(proof),local_cache=cache))
        P.matrix.cache_clear()
    return dict(route='certified_magnitude_stability',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        seeds=C.SEEDS,history=history,worlds=len(payload[2]),scope=scope,folds=folds,totals=totals,
        limits='Reused blocked upstream TRAIN. One-row path logits fixed by masked tokens; all alternative worlds preserve the specified reference partial function definedness, NOT necessarily story feasibility. Scope requires distinct strictly positive integers no greater than 999999, signed intermediate and final values. Exact means same partial function, including its full execution domain. Domain-only means the same rational map but a different signed domain. Equal-here is a function counterexample with coincident witness output; no claim that numeric separation is impossible.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=run(a.train)
    with a.out.open('x')as f:json.dump(d,f,indent=2,sort_keys=True)
