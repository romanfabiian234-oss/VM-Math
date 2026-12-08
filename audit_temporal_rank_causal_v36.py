"""Offline causal diagnosis; label interventions are never production inference."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_mixed_depth_v30 import replay,semantically_equal
from experiment_queue import atomic


def rank_replacement(reference,order,num_count,mode):
    import torch
    if (reference.shape[0]!=1 or reference.shape[-1]!=1 or len(order)!=4
        or len(set(order))!=4 or any(type(i) is not int or not 0<=i<num_count for i in order)):
        raise ValueError('one bounded visible chronology is required')
    result=reference.clone()
    if mode=='resequence':
        values=reference[0,order,0].sort().values
    elif mode=='ideal':
        values=torch.linspace(-.5,.5,4,device=reference.device,dtype=reference.dtype)
    elif mode=='reverse':
        values=reference[0,order,0].sort(descending=True).values
    else:
        raise ValueError('unknown diagnostic arm')
    result[0,order,0]=values
    # Distractors/padding and every unrelated tensor are untouched.
    return result


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic,choose_at_depth,OPS
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    if a.model_version==34:
        from train_neural_temporal_precedence_v34 import load_model
    elif a.model_version==35:
        from train_neural_temporal_equivariance_v35 import load_model
    else:
        raise ValueError('unsupported experimental topology')
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    raw=a.fixture.read_bytes()
    if sha256(raw).hexdigest()!=a.fixture_sha:raise ValueError('fixture seal differs')
    rows=json.loads(raw)['rows']
    if len(rows)!=40 or len({r['id'] for r in rows})!=40:raise ValueError('wrong independent panel')
    model,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('weights seed differs')
    executor=load_executor(a.executor,expected_sha256=a.executor_sha)
    counts=defaultdict(Counter);pair=defaultdict(lambda:defaultdict(list));details=[]
    interventions=('raw','resequence','reverse','ideal')
    for i,row in enumerate(rows):
        digits=list(map(int,re.findall(r'[0-9]+',row['text'])))
        inp=collate([row['text']]); n=int(inp['num_mask'][0].sum())
        if n!=len(digits):raise ValueError('unexpected input physical inventory')
        with torch.inference_mode():
            base=model(**inp,dynamic=True)
            original=choose_dynamic(base,num_count=n)
            actual=execute_learned(executor,digits,original['plan'])
            # Only after unchanged forward and answer may the diagnosis see the labels.
            gold=row['plan']; depth=row['depth'];order=row['event_order']
            if (len(gold)!=1+2*depth or gold[::2]!=order[:depth+1] or
                any(not 0<=v<=127 for v in replay(gold,digits)) or replay(gold,digits)[-1]!=row['answer']):
                raise ValueError('wrong independent plan or replay')
            modes=interventions if i%2 else (interventions[0],*reversed(interventions[1:]))
            row_results={}
            for variant in modes:
                trace=[]
                if variant=='raw':
                    out=model(**inp)
                    prediction=choose_at_depth(out,original['predicted_depth'],num_count=n)
                    if prediction['plan']!=original['plan'] or any(not torch.equal(base[k],out[k]) for k in base if torch.is_tensor(base[k])):
                        raise ValueError('unchanged duplicate model prefix differed')
                    predicted_depth=original['predicted_depth']
                else:
                    def hook(_,args,mode=variant):
                        if len(args)!=1:raise ValueError('rank feature hook contract differs')
                        changed=rank_replacement(args[0],order,n,mode)
                        trace.append((args[0].clone(),changed))
                        return (changed,)
                    handle=model.temporal_rank.register_forward_pre_hook(hook)
                    try:out=model(**inp)
                    finally:handle.remove()
                    if len(trace)!=1 or not torch.equal(trace[0][0],out['temporal_ranks'][...,None]):
                        raise ValueError('rank intervention not executed exactly once')
                    if not torch.equal(out['precedence_logits'],base['precedence_logits']):
                        raise ValueError('intervention modified upstream order logits')
                    predicted_depth=2+int(out['depth_logits'][0].argmax())
                    prediction=choose_at_depth(out,predicted_depth,num_count=n)
                p=prediction['plan']
                known=choose_at_depth(out,depth,num_count=n)['plan']
                learned=actual if variant=='raw' else execute_learned(executor,digits,p)
                # Class order is chosen by the model, not inferred from a text heuristic.
                predicted_ops=[OPS[int(out[f'op{j+1}'][0].argmax())] for j in range(depth)]
                conditional=[gold[0]]
                for op,num in zip(predicted_ops,gold[2::2],strict=True):conditional.extend((op,num))
                forced=execute_learned(executor,digits,conditional)
                values=dict(rows=1,depth_correct=predicted_depth==depth,
                    anchor_correct=int(out['anchor_logits'][0].argmax())==gold[-1],
                    correct_plan=semantically_equal(p,gold),correct_plan_with_known_depth=semantically_equal(known,gold),
                    raw_or_intervened_neural_correct=learned['status']=='ok' and learned['answer']==row['answer'],
                    all_ops_correct=predicted_ops==gold[1::2],
                    known_pointers_neural_correct=forced['status']=='ok' and forced['answer']==row['answer'])
                counts[variant].update(values);counts[f'{variant}:depth{depth}'].update(values)
                pair[variant][row['parent']].append(values)
                row_results[variant]=values
            details.append(dict(id=row['id'],metrics=row_results))
    for variant in interventions:
        if len(pair[variant])!=20 or any(len(v)!=2 for v in pair[variant].values()):
            raise ValueError('scope mismatch in paired intervention')
        counts[variant]['pairs_both_answers']=sum(all(v['raw_or_intervened_neural_correct'] for v in rows)
                                               for rows in pair[variant].values())
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,deployed_variants=[],details=details,seed=a.seed,arm=cfg['arm'],model_version=a.model_version,
        fixture_sha256=a.fixture_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
        cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,
        methodology='frozen networks; raw answer committed first; resequence and reverse preserve rank value multiset, ideal modifies relative magnitude; rank labels and known pointers only in offline diagnostic'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--model-version',type=int,required=True,choices=(34,35))
    p.add_argument('--seed',type=int,required=True,choices=(37,83))
    for key in ('weights','executor','fixture','out'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('executor-sha','fixture-sha'):p.add_argument('--'+key,required=True)
    p.add_argument('--threads',type=int,default=1,choices=(1,))
    run(p.parse_args())
