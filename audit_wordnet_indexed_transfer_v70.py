"""Matched frozen exact-index versus hashed transfer on held lexical relations."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_word_relation_transfer_v68 import known_edge_holdout,INDEPENDENT_SHA
from experiment_queue import atomic


def score(rows,model,index,arm):
    import torch
    from neural_wordnet_indexed_v70 import collate
    result=defaultdict(Counter)
    with torch.inference_mode():
        for start in range(0,len(rows),64):
            r=rows[start:start+64]
            pairs=[q for x in r for q in ((x['anchor'],x['synonym']),(x['anchor'],x['negative']))]
            z=model(**collate(pairs,index,arm=arm)).tolist()
            for j,x in enumerate(r):
                a,b=z[2*j:2*j+2]
                n=sum(x[k] in index for k in ('anchor','synonym','negative'))
                stats=dict(rows=1,synonym_above_negative=a>b,tie=a==b,positive=a>0,negative=b<=0,both=a>0 and b<=0,margin=a-b)
                for group in ('all',f'known:{n}',f"pos:{x['pos']}",f"category:{x['category']}"):result[group].update(stats)
    return result


def run(a):
    import torch
    from train_wordnet_indexed_v70 import load_model,load_index
    from vm_wordnet_relation_data_v68 import training_rows,_pair
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    m,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError('wrong frozen V70 fit')
    index=load_index(a.source,a.seed,expected_sha256=cfg['coverage']['word_index_sha256'])
    train=training_rows(a.seed,parents=5000,source=a.source)
    exact={_pair(r['left'],r['right']) for r in train}
    if set(index)!={v for k in exact for v in k}:raise ValueError('reconstructed index exact set differs')
    held,scope=known_edge_holdout(a.seed,a.source,train)
    b=a.fixture.read_bytes()
    if sha256(b).hexdigest()!=INDEPENDENT_SHA:raise ValueError("independent lexical judgements changed")
    all_rows=json.loads(b)['triplets']
    if len(all_rows)!=32 or len({r['id'] for r in all_rows})!=32:raise ValueError('wrong independent inventory')
    disjoint=[r for r in all_rows if _pair(r['anchor'],r['synonym']) not in exact and _pair(r['anchor'],r['negative']) not in exact]
    result=dict(known_word_unused_wordnet_edges=score(held,m,index,a.arm),independent_all_descriptive=score(all_rows,m,index,a.arm),
        independent_no_exact_pair_overlap=score(disjoint,m,index,a.arm))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    scope['independent_disjoint']=len(disjoint)
    atomic(a.out,dict(results=result,coverage=scope,seed=a.seed,arm=a.arm,
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),fixture_sha256=INDEPENDENT_SHA,
       cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       description='Exact same genuinely unused OEWN edges and author triplets as V68; no label or human explanation is a model input.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('source','weights','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('indexed','hashed'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
