"""All pairs on the same 516 controlled observations. No timing, fitting or new corpus."""
import argparse,json,itertools,hashlib
from pathlib import Path
from collections import Counter,defaultdict
import d12xa3_pairs as P
import d12xa3_rc1 as R
H=R.H
assert H(Path(P.R.__file__))=='206ba8900b886947ce9e1ef10f2520db14684e1276dbfcfbd8c0a03fe408c8a7'
assert H(Path(R.__file__))=='4722567907e5373b4ed998b0c48ab40253b3971d0711417db0a2274c01e797a5'
TASKS={'directed_offset':(3,1,0,True),'signed_difference':(1,1,0,True),
       'absolute_gap':(1,1,0,False),'shifted_gap':(1,1,1,False)}
def cart(A):
    return {(a,b)for a,_ in A for _,b in A}
def compute(k,x,y):
    return dict(directed_offset=3*x-y,signed_difference=x-y,
        absolute_gap=abs(x-y),shifted_gap=abs(1+x-y))[k]
def stats():
    return dict(pairs=Counter(),outputs={k:Counter()for k in TASKS})
def one(n,E,err,worlds,out,digest):
    frames=dict(P._frames(n,E,err))
    groups=P.R._clauses(n,E)
    drops=[None]+([t for t,_ in groups]if err else [])
    subsets={t:[z for z,miss in worlds if not miss or miss==[t]]for t in drops}
    assert set(frames)=={t for t,v in subsets.items()if v}
    observed={tuple(sorted((a,b)))for a,b,*_,y in E if y is not None}
    for i,j in itertools.combinations(range(n),2):
        stat=out[str(err)+'/'+('measured_pair'if (i,j)in observed else 'unmeasured_pair')]
        totals=stat['pairs']
        actual=set();within=set();clean=set()
        for t,frame in frames.items():
            S=P._same(frame,i,j)
            assert S=={(z[i],z[j])for z in subsets[t]}
            actual|=S;within|=cart(S)
            if t is None:clean=S
        oracle={(z[i],z[j])for z,miss in worlds if len(miss)<=err}
        assert actual==oracle
        loose=cart(actual)
        assert clean<=actual<=within<=loose
        sat=bool(actual)
        neither=len(loose)==4
        totals['all']+=1;totals['feasible']+=sat;totals['single_pair']+=len(actual)==1
        totals['neither_forced']+=neither;totals['cartesian_excess']+=actual!=loose
        totals['same_drop_cartesian_excess']+=actual!=within
        totals['additional_cross_drop_excess']+=within!=loose
        totals['lost_clean_consistency']+=sat and not clean
        for k,op in TASKS.items():
            target=(i,j)+op
            result=P.query(n,E,target,err)
            assert result['pairs']==tuple(sorted(oracle))
            expect={compute(k,x,y)for x,y in oracle}
            assert result['values']==tuple(sorted(expect))
            assert result['role_certain']==(len(actual)==1) and result['neither_forced']==neither
            assert result['status']==('inconsistent'if not sat else 'certain'if len(expect)==1 else 'uncertain')
            digest.update((json.dumps([i,j,k,err,result],sort_keys=True,separators=(',',':'))+'\n').encode())
            if not sat:continue
            def certain(S):return len({compute(k,x,y)for x,y in S})==1
            q=stat['outputs'][k]
            locked=len(expect)==1
            q['certain']+=locked;q['certain_neither']+=locked and neither
            q['cartesian_misses']+=locked and not certain(loose)
            q['within_drop_misses']+=locked and not certain(within)
            q['cross_drop_only_misses']+=locked and certain(within)and not certain(loose)
            q['false_certain_clean_only']+=not locked and certain(clean)

def controls():
    # Two pins. An omission can free either outer sign, never both in the same state.
    E=((0,1,3,1,0,True,-4),(1,2,3,1,0,True,2))
    q=P.query(3,E,(0,2,1,1,1,False))
    assert q['pairs']==((-1,-1),(-1,1),(1,1))and q['values']==(1,) and q['neither_forced']
    r=P.query(3,E,(2,0,1,1,1,False))
    assert r['values']==(1,3)
    # Two disjoint parity chains, each forces opposite endpoints. No endpoint is anchored.
    F=((0,1,1,1,0,False,0),(1,3,1,1,0,False,2),
       (0,2,1,1,0,False,0),(2,3,1,1,0,False,2))
    a=P.query(4,F,(0,3,1,1,0,False));d=P.query(4,F,(0,3,1,1,0,True))
    assert a['neither_forced'] and a['values']==(2,)and d['values']==(-2,2)
    # Nonaffine implication, exact zero-error no +− pair.
    G=((0,1,1,1,1,False,1),)
    assert P.query(2,G,G[0][:-1],0)['values']==(1,)
    assert P.query(2,G,G[0][:-1],1)['values']==(1,3)
    assert P.query(2,(),(0,1,0,0,7,True))['values']==(7,)
    assert P.query(2,((0,1,1,1,1,True,0),),(0,1,0,0,7,True),0)['status']=='inconsistent'
    bad=[None,(0,1,1),(0,0,1,1,0,True),(0,1,1,1,0,1),(0,1,-1,1,0,False),(0,1,1,1,0.0,False)]
    for x in bad:
        try:P.query(3,E,x)
        except ValueError:pass
        else:raise AssertionError('malformed')
    return dict(cross_omissions=q,reverse_query=r,parity=a,directed=d,malformed=len(bad))
def check(paths):
    out=defaultdict(stats);digest=hashlib.sha256()
    count=0
    for k,path in paths.items():
        assert H(path)==R.FILES[k]
        for line in path.read_bytes().splitlines():
            n,style,ch,index,E=json.loads(line)
            if n>8:continue
            E=tuple(map(tuple,E))
            w=[(z,R.miss(z,E))for z in itertools.product((-1,1),repeat=n)]
            for e in (0,1):one(n,E,e,w,out,digest)
            count+=1
    assert count==516
    return dict(stats=out,rows=count,controls=controls(),projection=digest.hexdigest(),tasks=TASKS)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--controls',type=Path);p.add_argument('--timing',type=Path);p.add_argument('--threads');a=p.parse_args()
    files={k:getattr(a,k)or a.out.with_name('d12xa3-rxdata.'+k+'.jsonl')for k in R.FILES}
    d=check(files)
    a.out.write_text(json.dumps(dict(route='RC1 exact joint projection, typed numeric answer sets not counts',source_sha=H(Path(__file__)),core=H(Path(P.__file__)),inputs=R.FILES,**d),sort_keys=True,indent=1))
