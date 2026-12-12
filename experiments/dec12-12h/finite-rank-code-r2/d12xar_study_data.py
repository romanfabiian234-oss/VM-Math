"""TRAIN-only language to exact signed 3-leaf functions.
Program order i,j,k,u,v. Names first/second/third denote variables,
never ordinal numeral literals. Exact division is part of the task.
"""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256,sha1
import sys,json,argparse,re
import d12xar_symbol as S
E=S.E

def reader():
    path=Path(__file__).resolve().parent/'d12xar_reader'
    for f,digest in [('d12a_runtime.py','c773b7adec614bf893818ff26dba48a8c7322172'),
      ('d12a_portable_fit.py','21cd601e7c5df628ea77cb511bcfe3bd121d02dd'),
      ('d12a_broad_package.py','b59beb9e0018b7fcd73da7534be729e95f98fce1')]:
        b=(path/f).read_bytes()
        assert sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==digest
    sys.path.insert(0,str(path))
    import d12a_broad_package as B
    assert B.ext is E
    return B

def digest(obj):
    return sha256(json.dumps(obj,ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
def synthetic():
    # Each phrase format preserves ordered subtraction/division. The named
    # register is always the first operation. Depth, not punctuation, binds it.
    first=['the sum of {a} and {b}','the result of subtracting {b} from {a}',
           'the product of {a} and {b}','the exact quotient of {a} by {b}']
    second=['{a} plus {b}','{a} minus {b}','{a} times {b}','{a} exactly divided by {b}']
    third=['add {b} to {a}','subtract {b} from {a}','multiply {a} by {b}','divide {a} exactly by {b}']
    def expr(name,a,b,o):
        return name[o].format(a=a,b=b)
    out=[]
    for idx,p in enumerate(E.plans()):
        i,j,k,u,v=p
        x,y,z=['the '+['first','second','third'][j]+' input'for j in p[:3]]
        left,right,op=('the subtotal',z,v) if v<4 else (z,'the subtotal',1 if v==4 else 3)
        A,B,C=[expr(q,x,y,u) for q in [first,second,third]]
        D,F,G=[expr(q,left,right,op) for q in [first,second,third]]
        versions=[
          f'let the subtotal be {A} . compute {D} .',
          f'for the subtotal take {B} . what is {F} ?',
          f'to form the subtotal , {C} . then {G} .',
          f'{C} to get the subtotal . return {D} .',
          f'let the subtotal be {B} . then {G} .',
          f'what is {F} if the subtotal is {A} ?']
        for style,text in enumerate(versions):
            out.append((tuple(text.split()),tuple(p),idx,style))
    assert len(set(r[0]for r in out))==len(out)==864
    return out

def natural(src):
    B=reader();hist=Counter();seen=defaultdict(list);raw=B.raw(src,'train')
    for item in raw:
        flag,r=B.qualify(item)
        if not r:hist[flag]+=1;continue
        t,p,x,y,h=r
        if len(x)!=3 or h is not None:hist['not_three_physical']+=1;continue
        if int(sha256(' '.join(t).encode()).hexdigest(),16)%7==0:
            hist['prior_reserve_excluded']+=1;continue
        assert S.D.evaluate(p,x)==y and S.D.Q.value(p,x)==y
        seen[t].append((t,tuple(p),x,y))
    rows=[]
    for t,items in seen.items():
        if len({E.key(r[1])for r in items})>1:hist['conflicting_mask']+=len(items);continue
        rows.append(items[0]);hist['duplicate_same']+=len(items)-1
    assert len(rows)+sum(hist.values())==len(raw)
    return rows,hist

def grouping(rows):
    # Link masked lexical neighbors before assigning TRAIN diagnostic folds.
    # Counts only form groups, never features for training.
    count=Counter(w for t,*_ in rows for w in set(t))
    parent=list(range(len(rows)))
    def get(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    sh=[]
    for t,*_ in rows:
        v=[w if count[w]>=5 else '*' for w in t]
        sh.append(set(zip(v,v[1:],v[2:])))
    for i in range(len(rows)):
        for j in range(i):
            if 20*len(sh[i]&sh[j])>=9*len(sh[i]|sh[j]):
                a,b=get(i),get(j);parent[max(a,b)]=min(a,b)
    grp=[get(i)for i in range(len(rows))]
    return [int(digest(['rank-code-r2',rows[i][0]]),16)%3 for i in grp],len(set(grp))
def opblock(p):
    u,v=p[-2:]
    return (u+({4:1,5:3}.get(v,v)))%4

def summarize(tr,te):
    classes={E.key(p)for _,p,*_ in tr}
    orbits={S.D.Q.orbit(p)for _,p,*_ in tr}
    assert not {t for t,*_ in tr}&{t for t,*_ in te}
    return dict(train=len(tr),val=len(te),seen_label=sum(E.key(p)in classes for _,p,*_ in te),
        seen_shape=sum(S.D.Q.orbit(p)in orbits for _,p,*_ in te),labels=len(classes),shapes=len(orbits))
def sets(data,natural_rows,f):
    yield 'style',0,[r for r in data if r[3]<4],[r for r in data if r[3]>=4]
    for k in range(4):
        yield 'composition',k,[r for r in data if opblock(r[1])!=k and r[3]<4],[r for r in data if opblock(r[1])==k and r[3]>=4]
    for k in range(3):
        yield 'natural',k,[r for r,j in zip(natural_rows,f)if j!=k],[r for r,j in zip(natural_rows,f)if j==k]
def run(src):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    x=synthetic();y,h=natural(src);f,g=grouping(y)
    return dict(route='rank_training_inputs',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
       upstream_sha=sha256(Path(src).read_bytes()).hexdigest(),authored=len(x),official_subset=len(y),
       groups=g,inputs=digest([x,y,f]),filter=h,
       folds=[dict(mode=mode,fold=k,**summarize(tr,te))for mode,k,tr,te in sets(x,y,f)],
       bounds='No held data. Exact arithmetic and visible provenance are screening checks, not semantic verification. Authored synthetic is an explicit formal language. TRAIN is separately evaluated, no pooling or transfer claim.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();d=run(a.train)
    with a.out.open('x')as f:json.dump(d,f,sort_keys=True,indent=2)
if __name__=='__main__':main()
