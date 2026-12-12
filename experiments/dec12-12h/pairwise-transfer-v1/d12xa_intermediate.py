"""Physical three-leaf subtrees in longer, exact marked integer arithmetic.
Uses TRAIN only. These are supervision hypotheses, not certified meanings.
Local y is an intermediate result, *not* necessarily the answer to the text.
"""
from collections import Counter
from pathlib import Path
from hashlib import sha256
import argparse,json
import d12xa_chart_public as C
B=C.B; U=C.U

def subtree(nodes,j):
    a,v,b=nodes[j]
    if (a[0],b[0])==('p','r'):
        a,b=b,a
        v={1:4,3:5}.get(v,v)
    if (a[0],b[0])!=('r','p'):return None
    assert a[1]<j
    x,u,y=nodes[a[1]]
    if x[0]!='p' or y[0]!='p' or len({x,y,b})!=3:return None
    return B.canonical((x[1],y[1],b[1],u,v))

def inventory(train):
    T,A,L=U.read(train)
    old={r[0]for r in T};prior={r[0]for r in A}
    seen=set();scope=[];info=[]
    for item in B.raw(train,'train'):
        try:t,ns=B.parse_extended(item['question'])
        except ValueError:continue
        if len(ns)<3 or t in old or t in seen or int(sha256(' '.join(t).encode()).hexdigest(),16)%7==0:continue
        steps=B.formulas(item['answer'])
        if not steps or not 3<=len(steps)<=9:continue
        _,nodes=B.graph(ns,steps)
        if not nodes:continue
        seen.add(t)
        mult=[Counter({('p',i):1})for i in range(len(ns))]
        def leaves(ref):
            return mult[len(ns)+ref[1]] if ref[0]=='r' else Counter({ref:1})
        for a,u,b in nodes:mult.append(leaves(a)+leaves(b))
        full=mult[-1]
        for j in range(1,len(nodes)):
            p=subtree(nodes,j)
            if p is None:continue
            y=steps[j][-1]
            assert B.runplan(ns,p)==y
            assert all(B.runplan(ns,B.lattice(len(ns))[i])==y for i in B.eqs(len(ns))[B.ext.key(p)])
            reused=any(full['p',i]!=1 for i in p[:3])
            implicit=any(w[0]=='k' for w in full)
            scope.append((t,p,ns,y,None))
            info.append((t in prior,reused,implicit,j==len(nodes)-1))
    f,g,meta=U.groups(T,A)
    ff,gg,more=U.groups(T,A+scope)
    assert ff==f and gg[:len(A)]==g
    return T,A,L,f,g,scope,info,gg[len(A):],more

def summary(train):
    T,A,L,f,g,X,M,F,meta=inventory(train)
    groups={}
    for k,keep in {
            'all':lambda old,reuse,imp,final:True,
            'novel':lambda old,reuse,imp,final:not old,
            'unique':lambda old,reuse,imp,final:not reuse,
            'novel_unique':lambda old,reuse,imp,final:not old and not reuse,
            'unique_pure':lambda old,reuse,imp,final:not imp and not reuse,
            }.items():
        vals=[(r,j)for r,m,j in zip(X,M,F,strict=True) if keep(*m)]
        groups[k]=dict(stories=len({r[0]for r,j in vals}),subtrees=len(vals),
            joint=Counter(str(r[1][3:]) for r,j in vals),folds=Counter(j for r,j in vals),
            classes=Counter(len(B.eqs(len(r[2]))[B.ext.key(r[1])]) for r,j in vals))
    assert not any(m[3]for m in M)
    return dict(route='three_leaf_intermediate_subtrees',groups=groups,meta=meta,
        pin=B.fingerprint([X,M,F]),fold_pin=B.fingerprint([f,g]),source=sha256(Path(__file__).read_bytes()).hexdigest(),
        note='No new validation or test examples. Unique means once in expanded trace, not confirmed word-level semantic provenance.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--train',type=Path);p.add_argument('--threads',type=int)
    a=p.parse_args()
    C.torch.set_num_threads(a.threads);C.torch.set_num_interop_threads(1)
    a.out.write_text(json.dumps(summary(a.train),indent=2)+'\n')
