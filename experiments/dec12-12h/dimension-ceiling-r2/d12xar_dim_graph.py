"""Unit rates as graph edges; finite complete enumeration on the three-leaf chart.
This is structural, not an annotation of an actual prompt.
"""
from itertools import combinations,product
from functools import lru_cache
from collections import Counter,defaultdict
import d12xar_dimensions as D

def labels(size,prefix=(0,)):
    """Restricted growth strings enumerate equality patterns up to name changes."""
    if len(prefix)==size:
        yield prefix;return
    for i in range(max(prefix)+2):
        yield from labels(size,prefix+(i,))
def canonical(edges):
    seen={}
    return tuple(seen.setdefault(x,len(seen))for edge in edges for x in edge)

def edges(z):return tuple(zip(z[::2],z[1::2],strict=True))
def vectors(z):
    return tuple(tuple((1 if i==u else 0)-(1 if i==v else 0)for i in range(1,max(z)+1))
                 for u,v in edges(z))
def tree(p,flip_inner=0,flip_outer=0):
    D.constraints(p)
    i,j,k,x,y=p
    goal=(0,1);fresh=iter(range(2,4))
    def descend(out,op,flip):
        if op==4 or op==5:
            a,b=descend(out,{4:1,5:3}[op],flip)
            return b,a
        if op==0 or op==1:return out,out
        u,v=out;w=next(fresh)
        a,b=((u,w),(w,v))if not flip else ((w,v),(u,w))
        if op==3:b=b[::-1]
        return a,b
    m,last=descend(goal,y,flip_outer)
    a,b=descend(m,x,flip_inner)
    ans=[None,None,None,goal];ans[i]=a;ans[j]=b;ans[k]=last
    return canonical(ans)

def all_rates():
    result=defaultdict(list)
    for z in labels(8):
        v=vectors(z);rank=len(D.rref(tuple(zip(*v,strict=True)))[0])
        mask=tuple(D.allows(q,v)for q in D.PLANS)
        result[mask].append((z,rank))
    return result

def common_relations(seq):
    # Test all equalities across numerator/denominator coordinates.
    # A universal disequality is meaningful only under the given abstract
    # full-rank model, NOT when units are specialized by an interpretation.
    return tuple((i,j,len({z[i]==z[j]for z in seq})==1,seq[0][i]==seq[0][j])
                 for i,j in combinations(range(8),2)if i//2!=j//2)
def run():
    atlas=D.atlas();rates=all_rates();assert sum(map(len,rates.values()))==4140
    minimum=Counter();detail=Counter();variation=defaultdict(set);graph_counter=Counter()
    examples={}
    for i,p in enumerate(D.PLANS):
        d=len(D.assignment(p)[0]);mask=atlas[i]
        forms=rates[mask];full=set(z for z,rank in forms if rank==d)
        generated={tree(p,u,v) for u,v in product((0,1),repeat=2)}
        assert full and generated<=full
        assert all(len(set(z))==d+1 for z in generated)
        assert all(len(set(z))>=d+1 for z in full)
        low=min(len(set(z))for z,rank in forms)
        minimum[(d,low)]+=1
        signs=common_relations(tuple(sorted(full)))
        detail[(d,len(generated),len(full),sum(c and t for _,_,c,t in signs),sum(not c for _,_,c,t in signs))]+=1
        variation[mask].add(tuple(sorted(generated)))
        graph_counter[(d,len(full),len(forms))]+=1
        if len(full)>len(generated)and 'nonlocal'not in examples:
            examples['nonlocal']=dict(plan=p,generated=sorted(generated),full=sorted(full))
        if low<d+1 and 'lower'not in examples:
            z,rank=min(forms,key=lambda x:len(set(x[0])))
            examples['lower']=dict(plan=p,full_dimension=d,min_tags=low,achieving=z,rank=rank)
    variations=Counter(len(x)for x in variation.values())
    return dict(total=4140,observed_masks=len(rates),systems=len(set(atlas)),
        min_tag_hist=sorted((*k,n)for k,n in minimum.items()),
        full_rank_vs_all=sorted((*k,n)for k,n in graph_counter.items()),
        relations=sorted((*k,n)for k,n in detail.items()),
        generated_sets_per_system=dict(variations),examples=examples)
if __name__=='__main__':print(run())
