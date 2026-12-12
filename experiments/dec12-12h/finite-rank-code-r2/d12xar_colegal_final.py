"""Frozen score application of the conditional numeric verifier."""
import d12xar_colegal_priority as N
from pathlib import Path
from hashlib import sha256
from collections import Counter
import argparse,json
def run(arrays):
    counts=Counter();folds=[]
    for data in arrays:
        local=Counter()
        for x,z,p in zip(data['inputs'],data['scores'],data['reference'],strict=True):
            row=N.certify(x.tolist(),z.tolist(),reference=p.tolist())
            local[row['status']]+=1
            if row['status']=='unstable':
                w=row['witness'];q=N.S.PLANS[N.S.chosen(w,z.tolist())];a=N.Q.value(tuple(p.tolist()),w);b=N.Q.value(q,w)
                assert a!=b and a==row['reference_value']and b==row['other_value']
                assert a is not None and b is not None
        counts.update(local);folds.append(local)
    assert sum(counts.values())==390 and counts['function_stable']==156
    residual=[[N.S.PLANS[i],N.S.PLANS[j],N.S.coverage()[i][j]]for i,j,k,x in N.atlas()if k=='unknown']
    return dict(route='conditional_numeric_replay',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        totals=counts,folds=folds,residual_catalogue_pairs=residual,
        limits='Each score row is a fixed masked chart over positive distinct inputs on the original reference-defined domain, not textual truth. Unknown is not an infeasibility claim.')
if __name__=='__main__':
    import numpy as np
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train',type=Path,help='Regenerate original OOF scores without using local archives')
    a=p.parse_args();data=[]
    if a.train:
        import d12xar_colegal_chart as R
        R.run(a.train,save=lambda k,blob:data.append(blob))
    else:
        root=a.out.parent/'d12xar-colegal-eval.json'
        assert sha256(root.read_bytes()).hexdigest()=='322cd0c331edbf27e4704efbc84d27edb90bcc9e2d8484ab1109908f92dd7667'
        for k,info in enumerate(json.loads(root.read_bytes())['folds']):
            path=root.with_suffix(f'.fold{k}.private.npz')
            assert sha256(path.read_bytes()).hexdigest()==info['local_cache']
            with np.load(path,allow_pickle=False)as safe:data.append(dict(safe))
    result=run(data)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)
