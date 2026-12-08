"""Independent V97 test: exact finite-cell proof and held longer decimal comparisons."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic


def symbols(rows,key,torch):
    return torch.tensor([[int(a) for a in r[key]] for r in rows],dtype=torch.long)


def run(a):
    import torch
    from torch.nn.functional import one_hot
    from train_neural_digit_relation_v97 import load_model
    from vm_digit_relation_holdout_v97 import holdout,transition_table
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter(); m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen digit comparator')
    stats={};panels={}
    with torch.inference_mode():
        table=transition_table()
        if len(table)!=300:raise ValueError('incomplete finite-state coverage')
        # Explicit discrete transitions; only offline reference generation knows digit order.
        triples=[(int(r['state']),int(r['digitA']),int(r['digitB'])) for r in table]
        if len(set(triples))!=300 or set(triples)!={(q,i,j) for q in range(3) for i in range(10) for j in range(10)}:
            raise ValueError('incorrect Cartesian coverage')
        state,d1,d2=(torch.tensor(v,dtype=torch.long) for v in zip(*triples,strict=True))
        out=m.transition(one_hot(state,num_classes=3).to(torch.float32),d1,d2)
        if tuple(out.shape)!=(300,3) or not torch.isfinite(out).all():raise ValueError('invalid cell output')
        values=out.argmax(-1).tolist(); labels=[int(r['expected']) for r in table]
        singleton=[int(m.transition(one_hot(state[i:i+1],3).float(),d1[i:i+1],d2[i:i+1]).argmax(-1)) for i in range(300)]
        best=out.topk(2,dim=-1).values
        minimum_margin=float((best[:,0]-best[:,1]).min())
        table_stats=defaultdict(Counter)
        for (q,i,j),pred,gold in zip(triples,values,labels,strict=True):
            for k in ('all',f'incoming:{q}'):table_stats[k].update(dict(rows=1,correct=int(pred==gold)))
        stats['finite_transition_table']=table_stats
        cert=(values==labels and singleton==labels and minimum_margin>0)
        for width in (4,8,12):
            rows=holdout(width)
            if len(rows)!=600 or any(r['width']!=width for r in rows):raise ValueError('unverified out-of-range test scope')
            left,right=(symbols(rows,k,torch) for k in ('left','right'))
            ys={};group=defaultdict(Counter)
            for name,hard in (('hard',True),('soft',False)):
                logits=m(left,right,hard=hard)['prefix_logits']
                if tuple(logits.shape)!=(600,width,3) or not torch.isfinite(logits).all():
                    raise ValueError('invalid held rollout')
                yh=logits[:,-1].argmax(-1).tolist()
                ys[name]=yh
                for r,y in zip(rows,yh,strict=True):
                    for s in ('all',str(r['bucket'])):
                        group[name+'_'+s].update(dict(rows=1,correct=int(y==r['label'])))
                lookup={r['id']:y for r,y in zip(rows,yh,strict=True)}
                for r in rows:
                    if r.get('mirror_id') is not None:
                        mirror=r['mirror_id']
                        if mirror not in lookup:raise ValueError('incomplete mirror fixture')
                        if r['id']<mirror:
                            group[name+'_mirror'].update(dict(pairs=1,consistent=int(lookup[r['id']]+lookup[mirror]==2),
                                      both_correct=int(lookup[r['id']]==r['label'] and lookup[mirror]==2-r['label'])))
            stats[str(width)]=group
            panels[str(width)]=sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    # Any contradiction blocks the mathematical finite-state claim.
    if cert and not all(stats[str(k)]['hard_all']['correct']==600 for k in (4,8,12)):
        raise ValueError('single-step table disagrees with actual composed hard execution')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,certificate=dict(finite_table_exact=cert, singleton_exact=sum(i==j for i,j in zip(singleton,labels,strict=True)), minimum_top2_logit_margin=minimum_margin,
      scope='If all 300 transitions match, the exact discrete decimal relation follows by induction for equal-width zero-padded digit strings at fixed artifact/math runtime. No language, signed/scaled values, soft recurrence or nearest-target proof.'),
      held_input_sha256=panels,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),arm=a.arm,seed=a.seed,
      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('active','control'),required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);run(p.parse_args())
