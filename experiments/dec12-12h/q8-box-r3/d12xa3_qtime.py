"""Post hoc Q8-box decision audit. Compact inputs remain synthetic and unchanged."""
from collections import defaultdict,Counter
from pathlib import Path
import argparse,json,platform,time,statistics,itertools
import d12xa3_qdata as D
Q=D.Q;X=Q.X;H=D.H
assert H(Path(D.__file__))=='3866eadd1fa7b7f92dbfda42f455e323b7cf291f408c521894b70302ba2fb505'
assert H(Path(Q.__file__))=='e24364b5037654c8722693ba839118281a714a51538578c7f3a7db07bec33f87'
SHA='a8170136f740ebe5f5488da382726021f70ba2367fd5badabf0bad20da46b647'

def regression():
    x=(1,1,1);s=((1,2,1,1),)
    outcomes=[]
    for a,b,nom,true,robust in [(0.,0.,0,0,False),(0.,1/128,0,1,False),
        (1/32,0.,0,0,True),(0.,1/32,1,1,False)]:
        z=((a,b,-1.),(2.,-1.,-1.))
        r=Q.encode(x,s,z)
        g,c,h=Q.decide(x,s,r)
        assert X.action(x,s,z)==(true,0)and (g,c)==((nom,0),robust)
        assert (h is None)==robust
        calls=[]
        assert Q.select(x,s,r,lambda:(calls.append(1),z)[1])==((true,0),not robust)
        assert len(calls)==int(not robust)
        outcomes.append([g,c,h,true])
    # Same bytes and support: a tie for nominal ID0 and a strict source ID1.
    assert Q.encode(x,s,((0.,0.,-1.),z[-1]))==Q.encode(x,s,((0.,1/128,-1.),z[-1]))
    for r in [bytes(6),bytes([255])*6]:
        try:Q.decide(x,s,r)
        except Q.OutOfBand:pass
        else:raise AssertionError('endpoint')
        assert Q.select(x,s,r,lambda:z)==(X.action(x,s,z),True)
    for bad in [None,b'',bytearray(6),[1]*6,bytes(5)]:
        try:Q.decide(x,s,bad)
        except ValueError:pass
        else:raise AssertionError('layout')
    for bad in [4.,-4.,127/32,-5.,float('inf'),float('nan'),False]:
        try:Q.encode(x,s,((bad,0.,-1.),z[-1]))
        except ValueError:pass
        else:raise AssertionError('out of domain')
    return dict(cases=outcomes,refuse=14)

def families(inp,path):
    assert H(inp)==D.ORIGINAL and H(path)==SHA
    batch=defaultdict(list)
    with path.open('rb') as f:
        for line in inp.read_bytes().splitlines():
            (m,sty,kind,i),(x,s,z)=D.G.frame(line)
            r=f.read(len(z)*len(z[0]))
            assert Q.encode(x,s,z)==r
            batch[m,sty,kind].append((x,s,z,r))
        assert f.read()==b''
    assert len(batch)==36 and all(len(b)==32 for b in batch.values())
    return batch

def examine(row):
    x,s,z,r=row
    g,c,h=Q.decide(x,s,r)
    full=X.action(x,s,z)
    n=len(x)
    q=Q.unpack(x,s,r)
    c0=Q.decide(x,s,r,'local')[1];c1=Q.decide(x,s,r,'price')[1]
    assert int(c0)<=int(c1)<=int(c)
    assert g==full or not c
    assert (h is None)==c
    if h is not None:
        d=sum(r[t*len(q[0])+j]-r[t*len(q[0])+k]for t,(j,k)in enumerate(zip(g,h)))
        changes=sum(k!=j for j,k in zip(g,h))
        assert 0<=d<=changes and (d!=changes or h<g)
    if len(s)<=10:
        assert g==X.exact_dp(x,s,q)
        assert (g if c else h)==X.exact_dp(x,s,Q.adverse(q,g))
    return full,dict(rows=1,raw=len(r),exact_bytes=8*len(r),nominal_wrong=int(g!=full),
        unsafe_same=int(not c and g==full),box=int(c),local=int(c0),price=int(c1),
        lossless_all=int(q==z),lossless_on_choices=int(all(q[t][j]==z[t][j]for t,opts in enumerate(X.options(x,s,z))for j in opts)),
        panel_bytes_box=len(r)*(1+8*(not c)),panel_bytes_switch=1+len(r)*(1 if c else 8),
        panel_bytes_price=len(r)*(1+8*(not c1)),panel_bytes_local=len(r)*(1+8*(not c0)))

def run(arm,batch):
    if arm=='encode':return [Q.encode(x,s,z)for x,s,z,r in batch]
    if arm=='full':return [X.action(x,s,z)for x,s,z,r in batch]
    if arm=='mask':return [X.exact_dp(x,s,z)for x,s,z,r in batch]
    if arm=='nominal':return [X.action(x,s,Q.unpack(x,s,r))for x,s,z,r in batch]
    return [Q.select(x,s,r,lambda:z,arm)for x,s,z,r in batch]

def bench(cases):
    totals=defaultdict(Counter);cells=[]
    for (m,style,kind),batch in cases.items():
        vals=[examine(row)for row in batch];truth=[g for g,_ in vals]
        stats=sum((Counter(d)for _,d in vals),Counter())
        for cohort in [kind,'all','main' if m<=6 else 'wide',kind+('_main'if m<=6 else '_wide')]:
            totals[cohort].update(stats)
        arms=['encode','full','nominal','local','price','box']+(['mask'] if m<=10 else [])
        initial={a:run(a,batch)for a in arms}
        assert initial['full']==truth and initial['encode']==[r[-1]for r in batch]
        if m<=10:assert initial['mask']==truth
        for a in ('local','price','box'):
            assert [g for g,fb in initial[a]]==truth and sum(not fb for g,fb in initial[a])==stats[a]
        ns=defaultdict(list)
        for i in range(5):
            for a in arms[i:]+arms[:i]:
                t=time.perf_counter_ns();res=run(a,batch);ns[a].append(time.perf_counter_ns()-t)
                assert res==initial[a]
        cells.append(dict(m=m,style=style,kind=kind,counts=stats,median_ns32={a:statistics.median(v)for a,v in ns.items()},trials=ns))
    assert totals['all']['rows']==1152
    return dict(totals=totals,cells=cells)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');p.add_argument('--input',type=Path);p.add_argument('--raw',type=Path)
    a=p.parse_args()
    d=dict(route='MA3 Q8 closure certificate and resident selective correction',source_sha=H(Path(__file__)),binary=SHA,ma3=D.ORIGINAL,python=platform.python_version(),
        controls=regression(),**bench(families(a.input or a.out.with_name('d12xa3-mdata.jsonl'),a.raw or a.out.with_name('d12xa3-qdata.bin'))))
    a.out.write_text(json.dumps(d,sort_keys=True,separators=(',',':')))
