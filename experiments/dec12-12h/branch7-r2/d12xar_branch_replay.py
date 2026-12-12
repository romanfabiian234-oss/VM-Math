"""Portable Branch7 reconstruction with optional fresh CPU training."""
from pathlib import Path
import json,hashlib,argparse
import d12xar_stack_compile as C
import d12xar_branch_data as B
S=B.S
def sha(b):return hashlib.sha256(b).hexdigest()
def reconstruct(row):
    seed=row['seed']
    old,_=S.train(seed)
    induced=S.recover(old,S.law(seed)[1])
    code=C.Compiled(bytes(induced[a,b,o] for o in range(7,10) for a in range(7) for b in range(7)))
    assert sha(code.values)==row['table']
    train=[(x,B.label(seed,x))for x in B.training(seed)]
    assert sha(json.dumps(dict(train=train,code=list(code.values)),separators=(',',':')).encode())==row['train']
    return code,train

def verify(row,code,train):
    s=row['seed'];views=B.panels(s)
    assert S.sha(views)==row['evaluation']
    assert len(B.compatible(B.public(s)))==row['n_orders']==24
    seen,closure=B.induce(train,code.execute)
    assert len(seen)==108 and len(closure)==196
    for name,queries in views.items():
        assert len(queries)==row['stats'][name]['total']
        for query in queries:
            k,x,y,t,f=query
            c=k,code.execute(x),code.execute(y)
            if name.startswith(('novel','mirror','noop')):assert c not in seen
            assert (t if closure[c] else f)==B.label(s,query)
    return views

def replay(row,archives=None):
    import d12xar_branch_model as M
    import d12xar_branch_metrics as A
    code,train=reconstruct(row);s=row['seed']
    seq=M.schedule(s);states={};j=B.SEEDS.index(s)
    for arm in M.ARMS[j:]+M.ARMS[:j]:
        if archives is None:
            model=M.Predicate(arm,s)
            assert len(M.fit(model,code,train,seq))==864
        else:
            path,meta=archives[s,arm]
            model=M.load(arm,s,path,meta['archive'])
            assert M.signature(model,code,train)==meta['fixture']
        states[arm]=model
    panels=verify(row,code,train)
    logits={a+'__'+name:M.logits(states[a],code,q)for name,q in panels.items()for a in M.ARMS}
    params={k:t.detach().numpy()for k,t in states['rank'].state_dict().items()}
    return A.assess(s,code,train,panels,logits,params)
def main():
    if not __debug__:raise RuntimeError('do not suppress assertions')
    p=argparse.ArgumentParser();p.add_argument('--fit',action='store_true');a=p.parse_args()
    d=Path(__file__).resolve().parent;meta=json.loads((d/'summary.json').read_bytes())
    for name,h in meta['modules'].items():assert sha((d/name).read_bytes())==h
    assert sha(Path(S.__file__).read_bytes())==meta['stack_data']
    assert sha(Path(C.__file__).read_bytes())==meta['stack_compile']
    if a.fit:
        import d12xar_branch_model as M
        M.setup()
    for row in meta['split']:
        if a.fit:print(json.dumps(replay(row),sort_keys=True))
        else:
            code,train=reconstruct(row);verify(row,code,train)
            print('verified',row['seed'],'arithmetic, TRAIN, panels and exact closure; no learned fit')
if __name__=='__main__':main()
