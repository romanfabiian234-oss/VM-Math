"""Post-hoc, matched foil position sensitivity on frozen V55 probes."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import process_time,perf_counter

from audit_neural_final_action_probe_v55 import tokenize,score
from experiment_queue import atomic

ORIGINAL='ae333a8f7bab71b980aeed9285fb45e8dde36acf504e627899dbbe7ce720b1b9'
MOVED='70b652e86b5921a0773b2edd3abaa81c0d16772893b1e763ea4500235b6986cb'


def read(path,digest):
    b=path.read_bytes()
    if sha256(b).hexdigest()!=digest:
        raise ValueError('incorrect frozen control fixture')
    return json.loads(b)['items']


def nums(txt):
    words,positions,*_=tokenize(txt)
    return [int(words[i]) for i in positions]


def collect(orig,moved):
    index={r['id']:r for r in orig}
    if len(index)!=24 or len(moved)!=24 or {r['original_id'] for r in moved}!=set(index):
        raise ValueError('incorrect frozen parent scope')
    pairs=defaultdict(list)
    for y in moved:
        x=index[y['original_id']]
        old=nums(x['prompt']); new=nums(y['prompt']); i,j=x['final_number_index'],y['final_number_index']
        if (sorted(old)!=sorted(new) or i!=len(old)-1 or j!=len(new)-2 or old[i]!=new[j]
            or any(x[k]!=y[k] for k in ('prefix_value','depth','operation','prefix_is_left','expected'))):
            raise ValueError('changed mathematical target or asymmetric foil')
        groups=['all']
        if x['prompt'].rsplit('. ',1)[1]==y['prompt'].rsplit('. ',1)[1]:
            groups.append('wording_unchanged')
        else:
            groups.append('question_quantity_relocated')
        for group in groups:pairs[group].append((x,y))
    if len(pairs['wording_unchanged'])!=20 or len(pairs['question_quantity_relocated'])!=4:
        raise ValueError('changed position contrast counts')
    return pairs


def run(a):
    import torch
    from train_neural_final_action_probe_v55 import load_model,score_row

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed or cfg['arm']!=a.arm:raise ValueError('wrong frozen arm')
    pairs=collect(read(a.original,ORIGINAL),read(a.moved,MOVED))
    result={}
    for k,panel in pairs.items():
        orig,moved=(list(v) for v in zip(*panel,strict=True))
        before=score(orig,model,a.arm)['all']
        after=score(moved,model,a.arm)['all']
        allpairs=Counter()
        for old,new in panel:
            u,v=[score_row(model,dict(prompt=x['prompt'],prefix_value=x['prefix_value']),arm=a.arm) for x in (old,new)]
            p=nums(old['prompt'])[u['final_number_index']]; q=nums(new['prompt'])[v['final_number_index']]
            op1,op2=u['operation'],v['operation']
            allpairs.update(rows=1,same_selected_number=p==q,same_selected_op=op1==op2,
                 same_predicted_side=u['prefix_is_left']==v['prefix_is_left'],
                 moved_foil_selected=v['final_number_index']==len(nums(new['prompt']))-1,
                 both_physical=u['final_number_index']==old['final_number_index'] and v['final_number_index']==new['final_number_index'])
        result[k]=dict(original=before,moved=after,paired=allpairs)
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,scope='post-hoc position sensitivity; not training or a new independent success gate',
        original_sha256=ORIGINAL,moved_sha256=MOVED,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('original','moved','weights','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--arm',choices=('full','no-question','no-text'),required=True)
    run(p.parse_args())
