"""Compare a matched direct answer pointer with a frozen neural numeric comparator."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic
from neural_digit_selection_v98 import pick
from neural_transfer_story import tokenize


def check(row):
    tokens,positions,*_=tokenize(row['prompt'])
    digits=[tokens[i] for i in positions]; values=list(map(int,digits))
    selected=[i for i,b in enumerate(row['eligible']) if b]
    if values!=row['values'] or len(values)!=len(row['eligible']) or not 2<=len(selected)<len(values) or row['intent'] not in (0,1):
        raise ValueError('invalid held physical candidates')
    key=max if row['intent'] else min
    target=key(values[i] for i in selected)
    if row['answer_index']!=next(i for i in selected if values[i]==target):
        raise ValueError('incorrect held selector target')
    return digits,selected


def run(a, *, model_api=None, min_rows=30, preflight=None):
    import torch
    if model_api is None:
        from train_neural_text_digit_selection_v99 import load_model, score_row
    else:
        load_model, score_row = model_api
    from train_neural_digit_relation_v97 import load_model as load_comparator
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    proof=json.loads(a.proof.read_bytes());cd=sha256(a.comparator.read_bytes()).hexdigest()
    if proof['weights_sha256']!=cd or not proof['certificate']['finite_table_exact']:
        raise ValueError('not the attested comparator')
    fixture=a.fixture.read_bytes()
    h=sha256(fixture).hexdigest()
    if h!=a.fixture_sha:raise ValueError('unsealed held stories')
    rows=json.loads(fixture)['items']
    if len(rows)<min_rows or len({r['id'] for r in rows})!=len(rows):raise ValueError('duplicate or undersized held panels')
    study=preflight(rows) if preflight else {}
    model,cfg=load_model(a.weights); comp,ccfg=load_comparator(a.comparator)
    if cfg['seed']!=a.seed or ccfg['seed']!=a.seed:raise ValueError('unexpected seed pairing')
    timers=Counter();stats=defaultdict(Counter);pairs=defaultdict(list);binding_pairs=defaultdict(list);pair_families=defaultdict(set);pair_depths=defaultdict(set)
    def apply(digits,eligible,intent):
        if not eligible:return None
        width=max(len(digits[i]) for i in eligible)
        t=torch.tensor([[[int(c) for c in digits[i].zfill(width)] for i in eligible]],dtype=torch.long)
        slot=int(pick(comp,t,'max' if intent else 'min')[0])
        return eligible[slot]
    with torch.inference_mode():
        t=perf_counter();pred=[score_row(model,{'prompt':r['prompt']}) for r in rows];timers['language_s']=perf_counter()-t
        for r,o in zip(rows,pred,strict=True):
            digits,g=check(r); e=o['eligible_indices']; intent=o['intent'];direct=o['direct_index'];gold=r['answer_index']
            if sorted(set(e))!=e or not all(type(i) is int and 0<=i<len(digits) for i in e) or len(o['direct_logits'])!=len(digits):
                raise ValueError('model output is not aligned to physical numbers')
            mask_direct=max(e,key=lambda i:o['direct_logits'][i]) if e else None
            t=perf_counter();composite=apply(digits,e,intent);timers['actual_comparison_s']+=perf_counter()-t
            oracle=apply(digits,g,r['intent'])
            row=dict(rows=1,eligible_exact=int(e==g),goal_exact=int(intent==r['intent']),direct_correct=int(direct==gold),
                     masked_direct_correct=int(mask_direct==gold),composed_correct=int(composite==gold),known_binding_correct=int(oracle==gold),
                     refused=int(composite is None),eligible_contains_answer=int(gold in e))
            tags=['all','long' if max(map(len,digits))>3 else 'short',str(r['group'])]
            if r.get('bridge_depth') is not None:tags.append('bridge_depth:'+str(r['bridge_depth']))
            for tag in tags:stats[tag].update(row)
            if r.get('pair_id') is not None:
                k=r['pair_id']; pairs[k].append(row);pair_families[k].add(r.get('pair_family'));pair_depths[k].add(r.get('bridge_depth'))
                logits=o['eligible_logits']
                if len(logits)!=len(digits) or not all(isfinite(x) for x in logits):
                    raise ValueError('invalid physical eligibility logits')
                binding_pairs[k].append((r['intent'],r['values'],r['eligible'],logits))

    for k,v in pairs.items():
        if len(v)!=2:raise ValueError('incomplete authored pair')
        if len(pair_families[k])!=1 or len(pair_depths[k])!=1:raise ValueError('pair stratum mismatch')
        family=next(iter(pair_families[k]))
        row=dict(pairs=1,both_composed=int(all(i['composed_correct'] for i in v)),both_direct=int(all(i['direct_correct'] for i in v)),
                                  both_masked_direct=int(all(i['masked_direct_correct'] for i in v)),
                                  both_bindings_exact=int(all(i['eligible_exact'] for i in v)),
                                  both_goals_exact=int(all(i['goal_exact'] for i in v)))
        stats['paired'].update(row)
        if family is not None:stats['paired:'+str(family)].update(row)
        depth=next(iter(pair_depths[k]))
        if depth is not None:stats['paired:depth:'+str(depth)].update(row)
    for (mode, nums, first, x), (other, rest, second, z) in binding_pairs.values():
        if mode!=other or nums!=rest:continue
        flips=[(1 if new else -1)*(b-c) for old,new,c,b in zip(first,second,x,z,strict=True) if new!=old]
        if flips:
            stats['paired_binding'].update(dict(pairs=1,flipped_slots=len(flips),correctly_ranked=sum(i>0 for i in flips),
              all_slots_ranked=int(all(i>0 for i in flips)),absolute_margin_sum=sum(flips)))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=stats,timing=timers,study=study,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
      comparator_sha256=cd,fixture_sha256=h,seed=a.seed,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
      scope='Both arms share the same trained language predictor: direct, direct restricted to own predicted set, and frozen neural comparator over own predicted set and intent. Oracle binding diagnostic is separately labeled.'))
if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','comparator','proof','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture-sha',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);run(p.parse_args())
