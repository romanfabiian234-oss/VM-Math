"""Matched original DEV-only check: does arithmetic training erase endpoint grounding?"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

from experiment_queue import atomic


def evaluate(model, prepared, raw, collate, torch):
    counters=defaultdict(Counter);groups=defaultdict(list)
    with torch.inference_mode():
        for text,(q,evs),row in zip(prepared.texts,prepared.labels,raw,strict=True):
            logits=model(**collate([text]))
            (j,source,target),=[(j,s,t) for j,s,t in evs if s and t]
            qlog,sl,tl=logits['query_logits'][0],logits['source_logits'][0,j],logits['target_logits'][0,j]
            def mass(x,idx):return x[list(idx)].logsumexp(0)
            direct=mass(sl,source)+mass(tl,target)
            reverse=mass(sl,target)+mass(tl,source)
            margin=float(direct-reverse)
            if not torch.isfinite(direct) or not torch.isfinite(reverse):
                raise ValueError('nonfinite directional evaluation')
            q_hit, s_hit, t_hit=int(qlog.argmax()) in q,int(sl.argmax()) in source,int(tl.argmax()) in target
            directional=margin>0
            whole=q_hit and s_hit and t_hit
            groups[row['parent']].append((directional,whole,row['family']))
            for k in ('total',row['family']):
                counters[k].update(rows=1,query=q_hit,source=s_hit,target=t_hit,both=s_hit and t_hit,
                                   whole=whole,direction_positive=directional,direction_margin_sum=margin)
    for x in groups.values():
        if len(x)!=2 or x[0][-1]!=x[1][-1]:raise ValueError('unmatched diagnostic parent')
        for k in ('total',x[0][-1]):
            counters[k].update(pairs=1,direction_pairs=all(r[0] for r in x),whole_pairs=all(r[1] for r in x))
    return counters


def run(a):
    import torch
    from neural_transfer_story_frames import Model,collate
    from neural_transfer_frames_semantic_warmup import prepare
    from train_neural_transfer_frames_semantic_v9 import load_model, SCHEMA
    from vm_transfer_atomic_semantic_data import atomic_rows
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    start,w=process_time(),perf_counter()
    data=list(atomic_rows(a.seed+900,parents=72,split='dev'))
    assert len(data)==144 and len({i['parent'] for i in data})==72
    prep=prepare(data)
    phases={}
    torch.manual_seed(a.seed)
    random=Model().eval()
    phases['initial']=evaluate(random,prep,data,collate,torch)
    hashes={}
    for k in ('aligned','swapped'):
        folder=a.root/f'transfer-semantic-v9-fit-{k}-{a.seed}'
        warm=folder/'warmup.pt'; finale=folder/'weights.npz'
        z=torch.load(warm,map_location='cpu',weights_only=True)
        contract=z['contract']
        if z['phase']!='warmup-complete' or contract['schema']!=SCHEMA or contract['seed']!=a.seed or contract['arm']!=k:
            raise ValueError('mismatched warmup checkpoint')
        weights,cfg=load_model(finale)
        if cfg!=contract:raise ValueError('mismatched finish checkpoint')
        model=Model().eval();model.load_state_dict(z['model'],strict=True)
        phases[k+'_warm']=evaluate(model,prep,data,collate,torch)
        phases[k+'_finished']=evaluate(weights,prep,data,collate,torch)
        hashes[k]=dict(warm_sha256=sha256(warm.read_bytes()).hexdigest(),
                       final_sha256=sha256(finale.read_bytes()).hexdigest())
    out=dict(seed=a.seed,results=phases,checkpoints=hashes,dev_sha256=prep.input_digest,
             dev_label_sha256=prep.label_digest,cpu_seconds=process_time()-start,wall_seconds=perf_counter()-w,
             methodology='matched DEV template families; raw-only forward, gold endpoints post-inference only')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
