"""Portable Name7 verification or fresh fit. Standard-library identification runs without torch."""
from pathlib import Path
import json,argparse,hashlib
import d12xar_ssa_data as D
import d12xar_ssa_compile as C
def verify(row):
    seed=row['seed'];data=D.train(seed);views=D.panels(seed,data)
    assert D.S.sha(data)==row['training'] and D.S.sha(views)==row['evaluation']
    chart=D.induce(data,tuple(row['context']))
    assert all(D.evaluate(word,*chart)==y for group in views.values() for word,y in group)
    return data,views,chart

def replay(row,archives=None):
    import d12xar_ssa_model as M
    import d12xar_ssa_metrics as G
    seed=row['seed']
    data,views,chart=verify(row)
    views['primitive']=[(x,D.evaluate(x,*chart))for x in G.primitive()]
    # The refit path uses the same schedules and no evaluation labels or metadata,
    # except for the two explicitly designated granted-role comparators.
    order=D.ARMS;i=D.SEEDS.index(seed);order=order[i:]+order[:i]
    seq=M.schedule(seed);states={}
    for arm in order:
        given=row['roles']if arm in ('granted','role')else None
        if archives is None:
            net,rate=M.model(arm,seed,given)
            history,n,tokens=M.fit(net,rate,data,seq)
            assert n==2880 and tokens==8709120
        else:
            path,metadata=archives[seed,arm]
            net=M.load(arm,seed,path,metadata['archive'],given)
            assert M.signature(net,data)==metadata['fixture']
        states[arm]=net
    pred={};report={}
    for arm in D.ARMS+('induction',):
        values={}
        for key,group in views.items():
            words=[x for x,y in group]
            if arm=='induction':values[key]=M.np.array([D.evaluate(w,*chart)for w in words])
            else:values[key]=M.np.concatenate([M.predict(states[arm],words[i:i+112]).numpy()for i in range(0,len(words),112)])
        metrics=G.metrics(values,views,row['zero'])
        if arm!='induction':
            arrays={k:v.detach().numpy()for k,v in states[arm].state_dict().items()}
            metrics['hard']=G.structural(arrays,*chart)
            if arm=='binding':
                try:
                    payload,cert=C.identify(*(arrays[k].tolist() for k in ('table','role','strength','pos')),*chart)
                    compiler=dict(payload_sha=hashlib.sha256(payload).hexdigest(),dilution=C.dilution(payload,cert))
                except ValueError as e:compiler=dict(status=str(e))
        report[arm]=metrics
    return dict(seed=seed,gate=G.gate(report),arms=report,compiler=compiler)

def main():
    if not __debug__:raise RuntimeError('do not suppress assertions')
    p=argparse.ArgumentParser();p.add_argument('--fit',action='store_true');a=p.parse_args()
    base=Path(__file__).resolve().parent;meta=json.loads((base/'summary.json').read_bytes())
    for name,h in meta['modules'].items():assert hashlib.sha256((base/name).read_bytes()).hexdigest()==h
    for row in meta['split']:verify(row)
    if not a.fit:print('Name7 data and context induction verified. No learned fit run.');return
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    for row in meta['split']:print(json.dumps(replay(row),sort_keys=True))
if __name__=='__main__':main()
