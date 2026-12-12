"""Reference checks of RX1 with direct ordered exact arithmetic and exhaustive sign states."""
from collections import Counter
from pathlib import Path
from hashlib import sha256
from itertools import product
import d12xa3_rx as X
import json,argparse
H=lambda p:sha256(p.read_bytes()).hexdigest()
CONTROL='92198f0a1f9d6c9e98e3fe672df286b4d62763230bc8e9a09e4fd57e2f2bc167'
TIMED='b7fd26a3fa034d5cb6f4622ff22446b44f0eca19d17919bf3e63150e397ae690'

def read(path,sha):
    assert H(path)==sha
    for line in path.read_bytes().splitlines():
        n,sty,ch,seed,E=json.loads(line)
        yield n,sty,ch,seed,tuple(map(tuple,E))

def truth(z,row):
    i,j,u,v,A,d,y=row
    val=(z[i]*u+A)-z[j]*v
    return (val if d else abs(val))==y

def brute(n,E):
    obs=[row for row in E if row[-1]is not None]
    states=list(product((-1,1),repeat=n))
    col=[[truth(z,row)for z in states]for row in obs]
    if any(sum(c)*4==3*len(c)for c in col):return dict(status='nonaffine')
    zero=one=total=0;witness=None;deleted=[0]*len(obs)
    for j,z in enumerate(states):
        errors=[t for t,c in enumerate(col)if not c[j]]
        if len(errors)>1:continue
        for t in range(len(obs)):
            if all(c[j]for k,c in enumerate(col)if k!=t):deleted[t]+=1
        if errors:one+=1
        else:zero+=1
        total+=1;witness=z
    return dict(status='inconsistent'if not total else 'unique' if total==1 else 'ambiguous',
        total=total,zero=zero,one=one,deletion_sum=sum(deleted),observed=len(obs),witness=witness if total==1 else None)
def fixed():
    single=(0,1,3,1,0,True,2)
    a=X.solve(2,(single,))
    assert (a['zero'],a['one'],a['total'],a['deletion_sum'])==(1,3,4,4)
    assert X.solve(2,((0,1,1,1,1,False,1),))=={'status':'nonaffine'}
    assert X.solve(2,((0,1,1,1,0,False,0),))['zero']==2
    assert X.solve(2,((0,1,0,0,0,False,0),))['zero']==4
    assert X.solve(2,((0,1,3,1,0,False,-2),))['one']==4
    assert X.solve(2,((0,1,1,1,1,False,None),))['zero']==4
    # A second row agrees on a shared pin already assigned, but contradicts on its other pin.
    # First pin is new, second is a contradiction. Whole row deletion is mandatory.
    conflict=(2,0,3,1,0,True,4)
    b=X.solve(3,(single,conflict))
    assert b['zero']==0 and b['one']==4 and b['candidate_count']==2
    c=X.solve(8192,())
    assert c['zero']==1<<8192 and c['one']==c['deletion_sum']==0
    assert c['status']=='ambiguous'
    duplicate=(1,0,3,1,0,True,2)
    bad=[(2,(single,duplicate)),(2,(single,single)),(True,()),(1,()),(8193,()),
        (2,[single]),(2,((0,1,1,2,0,0,1),)),(2,((0,1,3,1,0,True,1.),)),
        (2,((0,1,1,2,0,True,True),)),(2,((0,1,1,2,0,True,2**64),)),(2,((0,2,1,2,0,False,3),)),
        (2,((0,1,1,-2,0,True,3),)),(2,((0,1,1,1,1,False,1),(1,0,1,2,0,False,2)))]
    for n,rows in bad:
        try:X.solve(n,rows)
        except ValueError:pass
        else:raise AssertionError('bad input')
    return dict(refused=len(bad),deletion_two_pins=a,first_pin_mutates_before_conflict=b,empty_scale=8192)
def check(controls,timed):
    out={};all_results=sha256()
    for key,path,expected in [('controls',controls,CONTROL),('timed',timed,TIMED)]:
        counts=Counter()
        for n,sty,ch,seed,E in read(path,expected):
            counts['rows']+=1
            r=X.solve(n,E);other=X.solve(n,E,'rebuild')
            assert r==other
            counts[r['status']]+=1
            if r['status']!='nonaffine':
                assert r['deletion_sum']-r['observed']*r['zero']==r['one']
            if n<=8:
                truth0=brute(n,E)
                assert {k:v for k,v in r.items()if k!='candidate_count'}==truth0
                counts['brute']+=1
            all_results.update((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode())
        out[key]=counts
    assert out['controls']['rows']==480 and out['timed']['rows']==144 and not out['timed']['nonaffine']
    return dict(results_sha=all_results.hexdigest(),counts=out,fixed=fixed())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--controls',type=Path);p.add_argument('--timing',type=Path);p.add_argument('--threads');a=p.parse_args()
    r=check(a.controls or a.out.with_name('d12xa3-rxdata.controls.jsonl'),a.timing or a.out.with_name('d12xa3-rxdata.timing.jsonl'))
    a.out.write_text(json.dumps(dict(route='RX1 exact arithmetic controls and parity',source_sha=H(Path(__file__)),core=H(Path(X.__file__)),inputs=[CONTROL,TIMED],**r),sort_keys=True,indent=1))
