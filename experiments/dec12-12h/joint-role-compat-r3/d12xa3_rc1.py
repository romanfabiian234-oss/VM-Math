"""Independent direct truth tests and signed role count reduction examples. No performance timing."""
import argparse,json,itertools,hashlib
from collections import Counter
from pathlib import Path
import d12xa3_role_compat as X
H=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
FILES={'controls':'92198f0a1f9d6c9e98e3fe672df286b4d62763230bc8e9a09e4fd57e2f2bc167',
       'timing':'b7fd26a3fa034d5cb6f4622ff22446b44f0eca19d17919bf3e63150e397ae690'}

def miss(z,rows):
    wrong=[]
    for p,(i,j,u,v,A,d,y)in enumerate(rows):
        if y is None:continue
        out=(A+z[i]*u)-z[j]*v
        if (out if d else abs(out))!=y:wrong.append(p)
    return wrong

def oracle(n,E):
    states=list(itertools.product((-1,1),repeat=n))
    words=[miss(z,E)for z in states]
    special=any(sum(i not in mis for mis in words)*4==3*len(words)for i in range(len(E)))
    out=[]
    for budget in (0,1):
        ok=[(z,mis)for z,mis in zip(states,words)if len(mis)<=budget]
        current=X.solve(n,E,budget)
        cols=[{z[i]for z,_ in ok}for i in range(n)]
        f=tuple(next(iter(c))if len(c)==1 else None for c in cols)if ok else None
        common=set.intersection(*(set(m)for _,m in ok))if ok else set()
        ref=dict(status='inconsistent' if not ok else 'unique' if len(ok)==1 else 'ambiguous',
            forced=f,witness=ok[0][0]if len(ok)==1 else None,essential_omission=next(iter(common),None))
        assert current==ref
        out.append(ref)
    return special,out

def fixtures(paths):
    all_rows=Counter();groups={};digest=hashlib.sha256()
    for key,path in paths.items():
        assert H(path)==FILES[key]
        for line in path.read_bytes().splitlines():
            n,style,ch,index,rows=json.loads(line)
            if n>8:continue
            flag,outputs=oracle(n,tuple(map(tuple,rows)))
            all_rows['inputs']+=1;all_rows['sign_vectors']+=1<<n
            if flag:all_rows['nonaffine']+=1
            for b,r in enumerate(outputs):
                target=('three_cell'if flag else 'affine')+'/'+str(b)
                q=groups.setdefault(target,Counter())
                q[r['status']]+=1;q['essential_omission']+=int(r['essential_omission']is not None)
                if r['forced']:
                    q['forced_coordinates']+=sum(x is not None for x in r['forced'])
                digest.update((json.dumps(r,sort_keys=True,separators=(',',':'))+'\n').encode())
    assert all_rows['inputs']==516 and all_rows['nonaffine']==26
    return dict(totals=all_rows,statuses=groups,projection_sha=digest.hexdigest())

def reduction():
    c=Counter()
    for n in (2,3,4):
        edges=list(itertools.combinations(range(n),2))
        for mask in range(1<<len(edges)):
            pairs=[e for p,e in enumerate(edges)if mask>>p&1]
            E=tuple((i,i+n,1,1,0,False,2)for i in range(n))+tuple(
                (i,j+n,1,1,1,False,1)for i,j in pairs)
            IS={z for z in itertools.product((-1,1),repeat=n)if not any(z[i]==z[j]==1 for i,j in pairs)}
            full={z for z in itertools.product((-1,1),repeat=2*n)if not miss(z,E)}
            assert full=={z+tuple(-a for a in z)for z in IS}
            # One impossible logical response on a fresh pair consumes one error.
            F=E+((2*n,2*n+1,1,1,1,True,0),)
            assert sum(len(miss(z,F))<=1 for z in itertools.product((-1,1),repeat=2*n+2))==4*len(IS)
            assert X.solve(2*n,E,0)['status']=='ambiguous'
            assert X.solve(2*n+2,F,1)['essential_omission']==len(E)
            c['graphs']+=1;c['independent_sets']+=len(IS)
            c['clean_vectors']+=1<<(2*n);c['extended_vectors']+=1<<(2*n+2)
    return c

def controls():
    first=(0,1,1,1,1,False,1)
    pin=(0,2,3,1,0,True,2)
    bad=(1,2,1,1,1,True,0)
    conflict=(1,2,3,1,0,True,-4)
    assert X.solve(2,(first,),0)['forced']==(None,None) and miss((1,-1),(first,))==[0]
    unique=X.solve(3,(first,pin,bad))
    assert unique['essential_omission']==2 and unique['witness']==(1,1,1)
    split=X.solve(3,(first,pin,conflict))
    assert split['forced']==(None,None,1)and split['essential_omission']is None
    assert X.solve(3,(first,pin,conflict),0)['status']=='inconsistent'
    assert X.solve(3,(first,pin),0)['witness']==(1,1,1)
    assert X.solve(64,(),1)['forced']==(None,)*64
    assert X.solve(2,((0,1,0,0,0,True,None),),1)['forced']==(None,None)
    assert X.solve(2,((0,1,3,1,0,True,2),),1)['forced']==(None,None)
    assert X.solve(2,((0,1,3,1,0,False,-2),),1)['essential_omission']==0
    errors=[(65,(),0),(2,(first,first),0),(2,(first,(1,0,*first[2:])),0),(2,(),True),
        (2,(),2),(2,((0,1,3,1,0,1,2),),0),(2,((0,1,1,1,0,True,True),),0),
        (2,((0,1,1,1,0,True,1.),),1),(2,((0,2,1,1,1,False,1),),1),(3,[first],1)]
    for args in errors:
        try:X.solve(*args)
        except ValueError:continue
        raise AssertionError('malformed')
    return dict(nonaffine_with_pin_and_one_impossible=unique,conflicting_omissions=split,refusals=len(errors))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--controls',type=Path);p.add_argument('--timing',type=Path);p.add_argument('--threads');a=p.parse_args()
    paths={k:getattr(a,k)or a.out.with_name('d12xa3-rxdata.'+k+'.jsonl')for k in FILES}
    result=dict(route='RC1 satisfiability, forced signs and exact count reduction controls',source_sha=H(Path(__file__)),core=H(Path(X.__file__)),inputs=FILES,
        facts=fixtures(paths),reduction=reduction(),controls=controls())
    a.out.write_text(json.dumps(result,sort_keys=True,indent=1))
