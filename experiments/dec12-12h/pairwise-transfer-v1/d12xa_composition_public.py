"""TRAIN-only three-quantity experiments on pinned GSM8K TRAIN.
Place the eight source modules next to the released VM-Math chart, operation,
and transitive imports. Example using a local copy of the pinned corpus:
python d12xa_composition_public.py --train train.jsonl --stage check
Training stages: local, maps, resplit, shape, shape-resplit. These rerun
the experiments; all returned records aggregate over stories and omit raw
corpus text. Repeated splits are not independent new examples.
"""
from pathlib import Path
from collections import Counter
import argparse,json
import d12xa_intermediate as I
import d12xa_local_marginal as M
import d12xa_whole_maps as W
import d12xa_map_resplit_v2 as D
import d12xa_function_pool as F
import d12xa_orbit_shape as H
import d12xa_orbit_resplit as R
C=I.C;B=C.B;torch=C.torch

def summarize(row):
    out={k:v for k,v in row.items()if k not in ('folds','times','seconds','archive','histories','part','rows')}
    if 'folds'in row:
        out['folds']=[]
        for fold in row['folds']:
            if 'metrics'not in fold:out['folds'].append(fold);continue
            q={k:v for k,v in fold.items()if k in ('metrics','n','donor','maps','fold')}
            if 'scores'in fold:
                paired={}
                for key,vals in fold['scores'].items():
                    comp=fold['scores']['detach']
                    paired[key]=dict(numeric=sum(v[1]for v in vals),
                        wins=sum(a[0]>b[0]for a,b in zip(vals,comp,strict=True)),
                        losses=sum(a[0]<b[0]for a,b in zip(vals,comp,strict=True)))
                q['vs_detach']=paired
            out['folds'].append(q)
    for k in ('part','rows'):
        if k in row:out[k]=[summarize(q)for q in row[k]]
    return out

def check(train):
    T,A,L,f,g,X,Masks,Held,meta=I.inventory(train)
    if B.fingerprint([X,Masks,Held])!=M.PIN:raise ValueError('data mismatch')
    train3=[r for r in T if r[4]is None]
    assert len(train3)==409
    _,hist=W.prepare(train3,L)
    eligible=[r for r,m in zip(X,Masks)if not m[1]]
    local=M.pack(eligible)
    control=M.pack(eligible,True)
    assert torch.equal(local[1],control[1])
    programs=0
    for n in range(3,7):
        ids=H.index(n)
        assert len(set(ids))==len(H.ORDER)
        programs+=len(ids)
    return dict(route='verified_train_composition',stories=len(set(r[0]for r in X)),subtrees=len(X),unique=len(eligible),
       novel_unique=sum(not m[0] and not m[1]for m in Masks),pair_maps=hist,classes=len(H.ORDER),paths=programs)

def run(train,stage):
    skip=lambda z:None
    if stage=='check':return check(train)
    if stage=='local':return summarize(M.cv(train,skip))
    if stage=='maps':return summarize(W.cv(train,skip))
    if stage=='resplit':return summarize(D.cv(train,skip))
    if stage=='shape':
        data=[]
        pool=F.run(train,data.extend)
        return dict(route='shape',pool=summarize(pool),shape=summarize(H.run(train,data)))
    if stage=='shape-resplit':return summarize(R.run(train,skip,skip))
    raise ValueError('unknown stage')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2);p.add_argument('--stage',default='check')
    p.add_argument('--out',type=Path)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    data=json.dumps(run(a.train,a.stage),indent=2)
    if a.out:
        with a.out.open('x')as f:f.write(data+'\n')
    else:print(data)
