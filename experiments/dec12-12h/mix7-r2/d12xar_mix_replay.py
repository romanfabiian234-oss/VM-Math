"""Portable deterministic replay or fresh Mix7 fit. See README for setup and limits."""
from pathlib import Path
from itertools import product
from statistics import median
from collections import Counter
import hashlib,argparse,time,json
import d12xar_mix_data as D
import d12xar_mix_compile as C

def verify(row):
    seed=row['seed']
    d=D.train(seed);panels,stats=D.panels(seed,d)
    assert D.S.sha(d)==row['training'] and D.S.sha(panels)==row['evaluation']
    assert stats==row['stats']
    table,rules,evidence=D.induce(d,tuple(row['context']))
    assert evidence==row['identification']
    for k,v in panels.items():
        assert all(D.evaluate(x,table,rules)==y for x,y,*_ in v)
        if k.startswith(('switch','neutral')):
            assert all((u[1]!=v[1])==k.startswith('switch') and u[2:]==v[2:] for u,v in zip(v[::2],v[1::2],strict=True))
    return d,panels

def replay(row,archives=None):
    import d12xar_mix_model as M
    from d12xar_mix_metrics import metrics,gate,PRIMARY
    np=M.np;seed=row['seed'];d,panels=verify(row)
    table,rules,_,_,zero,_=D.law(seed)
    panels['primitive']=[((i,j,k),table[k-7][i][j],table[k-7][i][j],table[k-7][i][j],2)for i,j,k in product(range(7),range(7),range(7,13))]
    seq=M.schedule(seed);data={};cost={};states={};log={}
    order=D.ARMS;off=D.SEEDS.index(seed);order=order[off:]+order[:off]
    for arm in order:
        net,lr=M.model(arm,seed,rules if arm=='granted'else None)
        if archives is None:
            t=time.perf_counter()
            history,n,tokens=M.fit(net,lr,d,seq)
            elapsed=time.perf_counter()-t
            assert (n,tokens)==(2160,1693440)
        else:
            p,record=archives[seed,arm]
            net=M.load(arm,seed,p,record['archive'],rules if arm=='granted'else None)
            assert M.signature(net,d)==record['fixture']
            elapsed=record['fit_seconds']
        cost[arm]=dict(fit_seconds=elapsed,parameters=sum(p.numel()for p in net.parameters()))
        states[arm]=net
    r=states['relative']
    policy=sum((a if role=='L'else-a)>max(0,b)for (a,b),role in zip(r.route.detach().tolist(),rules,strict=True))
    try:
        payload,te,re,limit=C.certify(r.table.detach().tolist(),r.route.detach().tolist(),table,rules)
        compiler=dict(payload_sha=hashlib.sha256(payload).hexdigest(),safe_operations=limit)
    except ValueError as e:compiler=dict(reason=str(e))
    exact=D.induce(d,tuple(row['context']))[:2]
    xs={k:[q[0]for q in v]for k,v in panels.items()}
    def predict(arm,k):
        batch=xs[k]
        if arm=='induction':return np.array([D.evaluate(x,*exact)for x in batch])
        z=np.concatenate([M.predict(states[arm],batch[i:i+112]).numpy()for i in range(0,len(batch),112)])
        return z
    for arm in D.ARMS+('induction',):
        results={}
        for k,v in panels.items():
            _,gold,l,f,w=zip(*v,strict=True);pred=predict(arm,k)
            if arm!='induction':pred=pred.argmax(1)
            results[k]=metrics(pred,np.array(gold),xs[k],np.array(l),np.array(f),np.array(w),zero,k.startswith(('switch','neutral')))
        data[arm]=results
        log[arm]=[]
    for j in range(5):
        for arm in D.ARMS[j:]+D.ARMS[:j]+('induction',):
            t=time.perf_counter()
            for k in PRIMARY:predict(arm,k)
            log[arm].append(time.perf_counter()-t)
    for arm,v in log.items():cost.setdefault(arm,{})['median_pass_seconds']=median(v)
    return dict(seed=seed,results=data,gate=gate(data,{'relative':policy}),cost=cost,compiler=compiler)

def main():
    if not __debug__:raise RuntimeError('do not use -O')
    p=argparse.ArgumentParser();p.add_argument('--fit',action='store_true');args=p.parse_args()
    base=Path(__file__).resolve().parent
    config=json.loads((base/'summary.json').read_bytes())
    for name,h in config['modules'].items():
        assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h
    for r in config['split']:verify(r)
    if not args.fit:print('Split hashes, identification and exact control pass. No learned model run.');return
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))],lr=.001)
    for r in config['split']:print(json.dumps(replay(r),sort_keys=True))
if __name__=='__main__':main()
