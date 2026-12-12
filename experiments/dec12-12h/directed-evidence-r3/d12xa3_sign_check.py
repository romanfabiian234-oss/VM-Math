"""Finite DG3 exact verification by answer symbols, exhaustive directed subsets and corruption scripts."""
import json,argparse,itertools
from pathlib import Path
from collections import Counter
from hashlib import sha256
import d12xa3_sign as A
H=lambda p:sha256(p.read_bytes()).hexdigest()
GRAPHS='28273dbe9de8ef149325aae990ccbd93bf56108e18f10c0f2c53879d6a419f27'
CHANNEL='11d294a05f9ae6494ef558bfe5376703a66110851f7b0a79d168a4c5db424d70'

def footprint(edges,S):
    a=b=0
    for p,(i,j,u,v,c)in enumerate(edges):
        # compare real numeric responses, not graph-cut code
        first=100+(-u if S>>i&1 else u)
        second=100+(-v if S>>j&1 else v)
        if first-second!=u-v:a|=1<<p
        if abs(first-second)!=u-v:b|=1<<p
    return a,b
def checkroutes(coder):
    edges=coder.edges;count=0
    for t,paths in enumerate(coder.routes):
        assert len(paths)==2*coder.errors+coder.erasures+1
        used=set()
        for p,cur,chain in paths:
            assert coder.mask>>p&1 and p not in used and cur in edges[p][:2]
            used.add(p)
            for j in chain:
                i,h=edges[j][:2]
                assert not coder.mask>>j&1 and j not in used and cur in (i,h)
                used.add(j);cur=i+h-cur
            assert cur==t
            count+=1
    return count

def verify(n,edges,ks,cnt):
    m=len(edges);M=(1<<m)-1
    prices=[row[-1]for row in edges]
    allcuts=[footprint(edges,S)for S in range(1,1<<n)]
    records=[]
    for U in range(1<<m):
        d=min(((a&U)|(b&(M^U))).bit_count()for a,b in allcuts)
        cost=sum(c for j,c in enumerate(prices)if U>>j&1)
        records.append((d,cost))
    cnt['graphs']+=1;cnt['masks']+=len(records);cnt['numeric_flip_checks']+=len(records)*len(allcuts)
    for k in ks:
        cnt['targets']+=1
        result=A.design(n,edges,k)
        candidates=[i for i,(d,c) in enumerate(records)if d>=k]
        if not candidates:
            assert result['status']=='impossible'
            assert allcuts[result['cut']-1][0].bit_count()<k
            cnt['impossible']+=1
            continue
        U=result['mask']
        assert result['status']=='ok' and U in candidates
        assert result['cost']==records[U][1]==min(records[i][1]for i in candidates)
        cnt['possible']+=1
        # Explicit maximum downgrade cardinality for every ordered prefix.
        order=sorted(range(m),key=lambda p:(-prices[p],p))
        prefix=0;cuts=dict(result['kept_tight'])
        for j in order:
            prefix|=1<<j
            assert (prefix&U).bit_count()==min((prefix&i).bit_count()for i in candidates)
            cnt['prefix']+=1
            if U>>j&1:
                S=cuts[j];a,b=allcuts[S-1]
                i,h=edges[j][:2]
                assert S>>i&1 and S>>h&1
                assert ((a&U)|(b&(M^U))).bit_count()==k
                assert ((a&(U|M^prefix))|(b&(prefix&~U))).bit_count()==k
                cnt['tight']+=1
        coder=A.Decoder(n,edges,U,0,k-1)
        cnt['routes']+=checkroutes(coder)
        y=A.emit(n,edges,U,(1,)*n)
        assert coder.decode(y)==('unique',(1,)*n)
    if len(ks)==1:return result

def special(bridge,mixed):
    n,g,U=bridge
    cheap=15 # four cheapest edges, all in the left K4
    truth=(1,)*8
    false=(1,)*4+(-1,)*4
    a=A.emit(n,g,cheap,truth);b=A.emit(n,g,cheap,false)
    assert [j for j,(p,q)in enumerate(zip(a,b))if p!=q]==[6]
    assert all(x[0]<4 and x[1]<4 for x in g[:4])
    assert U.bit_count()==4 and sum(c for j,(*_,c)in enumerate(g)if U>>j&1)==18
    try:A.Decoder(n,g,cheap,1,0)
    except ValueError as e:assert e.args[0]=='insufficient distance'
    else:raise AssertionError('wrong design accepted')
    # Above budget, confusion can pass consistency even under an optimal design.
    dec=A.Decoder(n,g,U,1,0)
    y=A.emit(n,g,U,truth);opposite=(-1,)+truth[1:];r=A.emit(n,g,U,opposite)
    changed=[i for i in range(len(y))if y[i]!=r[i]]
    assert len(changed)==3
    tmp=list(y)
    for j in changed[:2]:tmp[j]=r[j]
    assert dec.decode(tuple(tmp))==('unique',opposite)
    assert dec.decode((0,0)+y[2:])==('inconsistent',None)
    assert dec.decode((None,)+y[1:])==('too_many_erasures',None)
    # Two zero or equal-offset degeneracies: action alphabet not injective.
    for u,v in [(3,3),(4,0),(0,0)]:
        assert len({s*u-t*v for s,t in itertools.product((-1,1),repeat=2)})<4
    bad=[lambda u=u,v=v:A.design(2,((0,1,u,v,1),),1)for u,v in [(3,3),(4,0),(0,0),(1,2)]]
    bad+=[lambda:A.design(8,g+g[:1],2),lambda:A.design(8,g,True),
          lambda:dec.decode(list(y)),lambda:dec.decode((True,)+y[1:]),
          lambda:dec.decode((1.0,)+y[1:]),lambda:dec.decode((2**128,)+y[1:]),
          lambda:A.Decoder(8,g,-1,0,0)]
    for call in bad:
        try:call()
        except ValueError:pass
        else:raise AssertionError('invalid')
    return dict(malformed=len(bad),cheap_mask=cheap,cheap_cost=10,bridge_mask=U,bridge_cost=18,bridge_corrupt_index=6,competing_weak_symbols=[a[6],b[6]],over_budget_wrong_accepted=changed[:2],mixed_mask=mixed[2])

def check(graph,channel):
    assert H(graph)==GRAPHS and H(channel)==CHANNEL
    named={};cases={};counts=Counter();stats={}
    for line in graph.read_bytes().splitlines():
        name,n,k,edges=json.loads(line);edges=tuple(map(tuple,edges))
        cnt=counts if name=='small'else Counter()
        sol=verify(n,edges,range(1,n+1)if name=='small'else [k],cnt)
        if name!='small':
            named[name]=(n,edges,sol['mask'])
            cases[name]=dict(counts=cnt,solution=sol)
    extra=special(named['bridge'],named['mixed'])
    cache={}
    for line in channel.read_bytes().splitlines():
        name,e,r,z,erase,j,kind=json.loads(line)
        n,g,U=named[name]
        key=(name,e,r);obj=stats.setdefault('/'.join(map(str,key)),Counter())
        if key not in cache:
            dec=A.Decoder(n,g,U,e,r);checkroutes(dec);cache[key]=dec
        word=A.emit(n,g,U,tuple(z));y=list(word)
        for h in erase:y[h]=None
        if j>=0:
            assert j not in erase
            i,h,u,v,_=g[j]
            x=(1-2*int(bool(kind&1)))*z[i]*u-(1-2*int(bool(kind&2)))*z[h]*v
            y[j]=0 if kind==4 else x if U>>j&1 else abs(x)
            if y[j]!=word[j]:obj['changed']+=1
            else:obj['same_mutation']+=1
        assert cache[key].decode(tuple(y))==('unique',tuple(z))
        obj['rows']+=1;obj['erased']+=len(erase)
    assert sum(v['rows']for v in stats.values())==50272
    return dict(small=counts,special=cases,controls=extra,scripts=stats)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads');p.add_argument('--graphs',type=Path);p.add_argument('--channel',type=Path);a=p.parse_args()
    res=check(a.graphs or a.out.with_name('d12xa3-sgdata.graphs.jsonl'),a.channel or a.out.with_name('d12xa3-sgdata.channel.jsonl'))
    a.out.write_text(json.dumps(dict(route='DG3 exhaustive alphabets, prices, cut witnesses and corruptions',source_sha=H(Path(__file__)),core=H(Path(A.__file__)),graphs=GRAPHS,channel=CHANNEL,**res),sort_keys=True,indent=1))
