"""Synthetic exercise, not language. Generator is held outside every interface optimizer."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import random,json
import d12xar_ssa_data as N
import d12xar_stack_data as S
import d12xar_bridge_core as C

WORLDS=tuple(zip(N.SEEDS,S.SEEDS,(6700417,7720013,8783573),strict=True))
REGIMES=('shift','redundant','full')
def digest(v):return sha256(json.dumps(v,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def literals(a,b):
    return bytes([x for t in a for row in t for x in row]+list(b))
def induce(a,b):
    p=N.induce(N.train(a),N.law(a)[2])
    old,_=S.train(b);q=S.recover(old,S.law(b)[1])
    return literals(*p),C.B.Compiled(bytes(q[i,j,k]for k in range(7,10)for i in C.N for j in C.N))
def true_iso(a,b):
    x=list(C.N);y=x.copy()
    random.Random(a*16661+631).shuffle(x);random.Random(b*14393+107).shuffle(y)
    return tuple(y.index(i)for i in x)
def build(a,b,key):
    t,roles,_,_=N.law(a);d,_,_,ops=S.law(b)
    oracle=tuple(random.Random(key).sample(C.N,7))
    add,minus,times=(7+ops.index(v)for v in range(3))
    rng=random.Random(610187*a+7129*b)
    def gen(n,base,target):
        for _ in range(20000):
            word=N._word(rng,rng.choice(S.shapes(n)),roles,base)
            if N.evaluate(word,t,roles)==target:return word
        raise AssertionError('reachability')
    def emit(left,right,o):
        i=N.evaluate(left,t,roles);j=N.evaluate(right,t,roles)
        unshifted=d[o-7][oracle[i]][oracle[j]]
        return [((left,right,o,r),d[add-7][unshifted][r])for r in C.N]
    path=[]
    for i,j in C.CYCLE[:-1]:path+=emit(gen(2,4000001,i),gen(2,4000001,j),minus)
    end=gen(2,4000001,6),gen(2,4000001,0)
    train={'shift':path,'redundant':path+emit(*end,minus),'full':path+emit(*end,add)}
    panel={}
    for n in (6,10):
        rows=[]
        for i,j in C.NOVEL:
            x=gen(n,5000001,i);y=gen(n,5000001,j)
            for o in (minus,add,times):rows+=emit(x,y,o)
        panel['novel'+str(n)]=rows
    panel['diagonal']=[row for i in C.N for o in (minus,add,times)
        for row in emit(gen(6,6000001,i),gen(6,6000001,i),o)]
    for equal in (False,True):
        rows=[];renamed=[]
        for op in range(7,16):
            for side in (0,1):
                for attempt in range(20000):
                    x,z=N._word(rng,rng.choice(S.shapes(6)),roles,7000001,contrast=(op,side,equal))
                    i=N.evaluate(x,t,roles);h=N.evaluate(z,t,roles)
                    if (i==h)==equal:break
                else:raise AssertionError('contrast')
                j=rng.choice([v for v in C.N if (i,v)in C.NOVEL and(h,v)in C.NOVEL])
                y=gen(6,7000001,j)
                views=emit(x,y,minus),emit(z,y,minus)
                for left,right in zip(*views):
                    assert (left[1]==right[1])==equal
                    rows.extend((left,right))
                # Preserve the same bijection across each contrast pair.
                old=sorted(set(N.names(x))|set(N.names(y)));new=dict(zip(old,N.ids(rng,len(old),8000001)))
                rename=lambda w:N.relabel(w,[new[k]for k in N.names(w)])
                for left,right in zip(emit(rename(x),rename(y),minus),emit(rename(z),rename(y),minus)):
                    renamed.extend((left,right))
        kind='neutral'if equal else'effect'
        panel[kind]=rows;panel[kind+'_renamed']=renamed
        assert [z for x,z in rows]==[z for x,z in renamed]
    return train,panel,oracle
def audit(a,b,key,source,dest):
    train,panel,truth=build(a,b,key)
    op=C.operations(dest);add=op['plus']
    iso=C.isomorphisms(source,dest)
    assert iso==(true_iso(a,b),)
    certificate=dict(seeds=[a,b],source=sha256(source).hexdigest(),dest=sha256(dest.values).hexdigest(),
        same_field_isomorphisms=len(iso),isomorphism_is_task_map=iso[0]==truth,
        train={k:digest(v)for k,v in train.items()},panel={k:digest(v)for k,v in panel.items()})
    views={}
    for k,rows in panel.items():
        cells=[C.cell(source,x)for x,z in rows]
        assert all(C.run(dest,add,truth,c)==z for c,(x,z)in zip(cells,rows))
        assert sorted(Counter(z for x,z in rows).values())==[len(rows)//7]*7
        if k.startswith('novel'):
            assert set(cells)=={(i,j,o,r)for i,j in C.NOVEL for o in (7,8,9)for r in C.N}
            assert len(cells)==588
        if k.endswith('_renamed'):assert cells==views[k[:-8]]
        if k.startswith(('neutral','effect')):
            assert all((cells[t]==cells[t+1])==k.startswith('neutral')for t in range(0,len(cells),2))
        views[k]=cells
    assert len(C.solve(dest,()))==5040
    certificate['panel_sizes']={k:len(v)for k,v in views.items()}
    certificate['regimes']={}
    for regime,observed in train.items():
        facts=C.constraints(source,dest,observed)
        worlds=C.solve(dest,facts)
        assert worlds==C.path_solve(dest,facts)
        assert truth in worlds and len(worlds)==(1 if regime=='full'else 7)
        assert set((i,j)for i,j,o,z in facts)==set(C.CYCLE[:len(facts)])
        assert len(observed)==len(facts)*7
        assert all(set(m[i]for m in worlds)==set(C.N)for i in C.N)if len(worlds)==7 else worlds==(truth,)
        shifts=tuple(tuple(dest.transition(z,v,add)for z in truth)for v in C.N)
        assert set(worlds)==({truth}if regime=='full'else set(shifts))
        x,z=observed[0]
        contradiction=C.constraints(source,dest,[*observed,(x,(z+1)%7)])
        assert contradiction is None and C.decide(C.possible(dest,add,C.solve(dest,contradiction),views['novel6'][0]))==('inconsistent',None)
        cells=views['novel6']
        sub={}
        for name,o in op.items():
            choice=[c for c in cells if c[2]==o]
            labels=[C.possible(dest,add,worlds,c)for c in choice]
            n=1 if regime=='full'else {'minus':1,'plus':7,'times':4}[name]
            assert len(labels)==196 and all(len(l)==n for l in labels)
            for c,l in zip(choice,labels):
                status,answer=C.decide(l)
                if n==1:assert status=='unique'and answer==C.run(dest,add,truth,c)
                else:assert (status,answer)==('abstain',None)
            sub[name]=dict(cells=len(choice),set_size=n)
        certificate['regimes'][regime]=dict(observed=len(observed),equations=len(facts),
            worlds=len(worlds),world_hash=digest(worlds),novel=sub)
    return certificate,train,panel

