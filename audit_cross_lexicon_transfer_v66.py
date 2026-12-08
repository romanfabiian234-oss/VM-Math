"""Compare same held arithmetic and order rendered in two independent lexical schedules."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import grade,numbers
from audit_paired_final_goal_v61 import paired_stats
from experiment_queue import atomic
import vm_paired_final_goal_data_v61 as v61
import vm_paired_final_goal_data_v64 as v64


def seal(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":")).encode()).hexdigest()


def two_lexicons(seed):
    frozen={k:[dict(r,pair_id=r['parent']) for r in generator.development_rows(seed,parents=48)]
           for k,generator in (('v61_rendered',v61),('v64_rendered',v64))}
    a,b=frozen.values()
    if len(a)!=96 or len(b)!=96:raise ValueError("evaluation population changed")
    keys=['id','parent','prefix_value','op','prefix_is_left','expected','final_number_index']
    for x,y in zip(a,b,strict=True):
        if any(x[k]!=y[k] for k in keys) or numbers(x['prompt'])!=numbers(y['prompt']) or x['prompt']==y['prompt']:
            raise ValueError("rendering changed the prescribed arithmetic")
    return frozen,seal([[r[k] for k in keys] for r in a])


def run(a):
    import torch
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    if a.version=='61':
        from train_neural_paired_final_goal_v61 import load_model,score_row
        same=v61
    else:
        from train_neural_counterbalanced_goal_v64 import load_model,score_row
        same=v64
    m,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed or cfg['arm']!=a.arm:raise ValueError('wrong frozen arm')
    train= same.training_rows(a.seed,parents=216)
    known={r['prompt'] for r in train}; aliases={r['provenance']['question_referent'] for r in train}
    grids,target=two_lexicons(a.seed)
    result={}
    for k,rows in grids.items():
        if any(r['prompt'] in known for r in rows) or len({r['prompt'] for r in rows})!=len(rows):
            raise ValueError("exact overlap with twin fit or repeated ephemeral dev")
        out=[score_row(m,dict(prompt=r['prompt'],prefix_value=r['prefix_value'])) for r in rows]
        by={(r['prompt'],r['prefix_value']):z for r,z in zip(rows,out,strict=True)}
        stats=grade(rows,lambda x:by[x['prompt'],x['prefix_value']],False)['all']
        pairs=paired_stats(rows,out,48)
        result[k]=dict(all_rows=stats,pairs=pairs,seen_exact_alias_rows=sum(r['provenance']['question_referent'] in aliases for r in rows),
                       distinct_aliases=len({r['provenance']['question_referent'] for r in rows}),prompt_sha256=seal([r['prompt'] for r in rows]))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,target_sha256=target,seed=a.seed,version=a.version,arm=a.arm,
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       scope="Same synthetic development arithmetic and different wording, oracle prefix. Synthetic diagnostic, never used for fitting or a general test."))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('active','detached'),required=True);p.add_argument('--version',choices=('61','64'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
