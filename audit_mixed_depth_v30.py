"""Measure actual learned stopping, static prediction parity and independent plan quality."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import perf_counter,process_time

from audit_three_step_story_v26 import canonical,replay as replay_three
from audit_gsm8k_two_step_planner import structural,replay as replay_two
from experiment_queue import atomic


def replay(p,d):
    return list(replay_two(p,d)) if len(p)==5 else replay_three(p,d)


def semantically_equal(p,q):
    if p is None or len(p)!=len(q):return False
    f=structural if len(p)==5 else canonical
    return f(p)==f(q)


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic,choose_at_depth
    if a.augmented_foil:
        from train_neural_augmented_foil_plan_v48 import load_model
    elif a.temporal_event_op:
        from train_neural_temporal_event_op_v37 import load_model
    elif a.temporal_equivariance:
        from train_neural_temporal_equivariance_v35 import load_model
    elif a.temporal_precedence:
        from train_neural_temporal_precedence_v34 import load_model
    elif a.temporal_anchor:
        from train_neural_temporal_anchor_v33 import load_model
    else:
        from train_neural_mixed_depth_v30 import load_model
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    data=a.fixture.read_bytes()
    if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('fixture seal differs')
    x=json.loads(data);rows=x['rows'] if isinstance(x,dict) else x
    if len(rows)!=40 or len({r['text'] for r in rows})!=40:raise ValueError('unexpected independent inventory')
    net,cfg=load_model(a.weights)
    if cfg['seed']!=a.seed:raise ValueError('seed mismatch')
    precedence_mode=a.temporal_precedence or a.temporal_equivariance or a.temporal_event_op or a.augmented_foil
    anchor_mode=a.temporal_anchor or precedence_mode
    permutation_panel=all('event_order' in r for r in rows)
    operation_panel=permutation_panel and all('event_operators' in r for r in rows)
    if a.aligned_js and operation_panel:
        raise ValueError('algebra interventions are not a text-permutation panel')
    cnt=[0];dynamic_ms=[];static_ms=[]
    def hook(*_):
        cnt[0]+=1
    handle=net.cell.register_forward_hook(hook)
    counts=defaultdict(Counter);groups=defaultdict(list);details=[];aligned=defaultdict(list)
    if a.aligned_js and not (permutation_panel and precedence_mode):
        raise ValueError('aligned JS requires a sealed permutation panel and compatible planner')
    try:
        with torch.inference_mode():
            warm=collate([rows[0]['text']]);net(**warm,dynamic=True);net(**warm)
            for ix,r in enumerate(rows):
                raw=r['text'];digits=list(map(int,re.findall(r'[0-9]+',raw)))
                batch=collate([raw])
                if int(batch['num_mask'].sum())!=len(digits):raise ValueError('visible numeral inventory differs')
                out={};steps={};elapsed={}
                for dyn in ([True,False] if ix%2 else [False,True]):
                    cnt[0]=0;t=perf_counter()
                    out[dyn]=net(**batch,dynamic=dyn)
                    elapsed[dyn]=perf_counter()-t;steps[dyn]=cnt[0]
                dynamic_ms.append(1000*elapsed[True]);static_ms.append(1000*elapsed[False])
                d=choose_dynamic(out[True],num_count=len(digits));prediction=d['predicted_depth']
                if steps[True]!=d['actual_steps'] or steps[False]!=3:
                    raise ValueError('actual counted recurrent calls disagreed with receipt')
                s=choose_at_depth(out[False],prediction,num_count=len(digits))
                def same_prefix(k,v):
                    t=out[False][k]
                    if k!='feedback_energy':
                        return torch.equal(v,t)
                    # The diagnostics retain one energy value per executed
                    # transition, so compare only the actually executed prefix.
                    n=steps[True]-1
                    if (v.shape!=(1,n) or t.shape!=(1,steps[False]-1) or
                        out[True].get('actual_feedback_calls')!=n):
                        return False
                    return torch.equal(v,t[:,:n])
                if s['plan']!=d['plan'] or any(not same_prefix(k,v)
                    for k,v in out[True].items() if isinstance(v,torch.Tensor)):
                    raise ValueError('dynamic and static executed prefix differs')
                gold=r['plan'];truth=(len(gold)-1)//2;traj=replay(gold,digits)
                if (truth not in (2,3) or (r.get('depth',truth)!=truth) or
                    any(not 0<=x<=127 for x in traj) or traj[-1]!=r['answer']):raise ValueError('fixture plan differs')
                known=choose_at_depth(out[False],truth,num_count=len(digits))['plan']
                p=d['plan']
                numeric=bool(p and replay(p,digits)[-1]==r['answer'])
                good=semantically_equal(p,gold)
                c1=dict(rows=1,depth_correct=prediction==truth,dynamic_steps=steps[True],static_steps=steps[False],
                        planned=p is not None,exact_plan=p==gold,equivalent_plan=good,answer_offline=numeric,
                        known_depth_equivalent=semantically_equal(known,gold),
                        known_depth_answer_offline=bool(known and replay(known,digits)[-1]==r['answer']))
                anchor_ok=None
                if anchor_mode:
                    # Read labels only after both forwards and the committed plan.
                    label=r.get('anchor_index',gold[-1])
                    if type(label) is not int or label!=gold[-1] or not 0<=label<len(digits):
                        raise ValueError('anchor is not the last included physical operand')
                    anchor=int(out[True]['anchor_logits'][0].argmax())
                    anchor_ok=anchor==label
                    c1['anchor_correct']=anchor_ok
                    c1['depth_and_anchor_correct']=anchor_ok and prediction==truth
                rank_ok=None;event_ok=None;local_count=None
                ordered_values=None
                if permutation_panel:
                    order=r['event_order']
                    if (len(order)!=4 or len(set(order))!=4 or any(type(i) is not int or not 0<=i<len(digits) for i in order)
                        or list(gold[::2])!=order[:truth+1]):
                        raise ValueError('chronological annotation differs')
                    ordered_values=[digits[i] for i in order]
                    if operation_panel:
                        from neural_mixed_depth_story_v30 import OPS
                        ref=r['event_operators']
                        if (len(ref)!=len(digits) or [i for i in range(len(ref)) if ref[i] is not None]!=sorted(order[1:]) or
                            any(ref[j] not in OPS for j in order[1:]) or [ref[j] for j in order[1:truth+1]]!=gold[1::2]):
                            raise ValueError('event operations include non-event or differ from verified plan')
                        if a.temporal_event_op:
                            local=out[True]['event_operator_logits'][0].argmax(-1)
                            picked=[OPS[int(local[i])] for i in order[1:]]
                            local_count=sum(p==ref[i] for p,i in zip(picked,order[1:],strict=True))
                            event_ok=local_count==3
                            c1.update(event_op_labels=3,event_op_correct=local_count,all_event_ops=event_ok)
                            # Operations attached to an independently identified position are diagnostic only.
                            trimmed=[gold[0]]
                            for j,i in enumerate(order[1:truth+1]):trimmed.extend((picked[j],i))
                            c1['known_pointers_local_head_numeric']=replay(trimmed,digits)[-1]==r['answer']
                    if a.aligned_js:
                        aligned[r['parent']].append((out[False],batch['num_mask'],order,truth))
                    if precedence_mode:
                        scores=out[True]['precedence_logits'][0]
                        sides=[float(scores[i,j])>0 for k,i in enumerate(order) for j in order[k+1:]]
                        rank_ok=all(sides)
                        c1.update(precedence_edges=6,precedence_correct=sum(sides),precedence_all=rank_ok)
                keys=['total',f'depth{truth}']
                if anchor_mode and 'family' in r:
                    keys.append('family:'+r['family'])
                for key in keys:
                    counts[key].update(c1)
                groups[r['parent']].append((truth,prediction==truth,good,digits,anchor_ok,rank_ok,ordered_values,r['answer'],gold[1::2],event_ok,r.get('event_order')))
                details.append(dict(id=r['id'],predicted_depth=prediction,actual_steps=steps[True],
                                    predicted_plan=p,correct_depth=prediction==truth,**c1))
    finally:handle.remove()
    if len(groups)!=20 or any(len(v)!=2 for v in groups.values()):
        raise ValueError('unexpected paired scope')
    if operation_panel:
        if any(v[0][0]!=v[1][0] or v[0][3]!=v[1][3] or v[0][7]==v[1][7] or
               v[0][10]!=v[1][10] or sum(l!=r for l,r in zip(v[0][8],v[1][8],strict=True))!=1 for v in groups.values()):
            raise ValueError('expected one operation intervention preserving visible values and chronology')
        if a.temporal_event_op:
            counts['total']['pairs_both_event_heads']=sum(all(w[9] for w in v) for v in groups.values())
    if permutation_panel:
        if not operation_panel and any(v[0][0]!=v[1][0] or v[0][6:9]!=v[1][6:9] for v in groups.values()):
            raise ValueError('permuting a story changed its chronology or task')
        if precedence_mode:
            counts['total']['pairs_both_precedence']=sum(all(r[5] for r in v) for v in groups.values())
    elif any({r[0] for r in v}!={2,3} or v[0][3]!=v[1][3] for v in groups.values()):
        raise ValueError('unexpected temporal-cutoff scope')
    counts['total']['pairs_both_depths']=sum(all(r[1] for r in v) for v in groups.values())
    counts['total']['pairs_both_plans']=sum(all(r[2] for r in v) for v in groups.values())
    if anchor_mode:
        counts['total']['pairs_both_anchors']=sum(all(r[4] for r in v) for v in groups.values())
        counts['total']['pairs_depths_and_anchors']=sum(all(r[1] and r[4] for r in v) for v in groups.values())
    comparison=None
    if a.aligned_js:
        from neural_temporal_equivariance_v35 import consistency_loss
        pooled=dict()
        for k in aligned:
            assert len(aligned[k])==2
            siblings=aligned[k]
            forward={name:torch.cat([v[0][name] for v in siblings],0) for name in siblings[0][0]}
            _,receipt=consistency_loss(forward,[v[2] for v in siblings],[v[3] for v in siblings],
                                        torch.cat([v[1] for v in siblings],0))
            pooled[k]=receipt
        comparison=dict(pairs=len(pooled),mean_js={key:sum(v[key] for v in pooled.values())/len(pooled)
             for key in ('loss','anchor_js','pointers_js','depth_js','operators_js')})
    actual=dict(dynamic_median_ms=median(dynamic_ms),static_median_ms=median(static_ms),
                dynamic_total_forward_ms=sum(dynamic_ms),static_total_forward_ms=sum(static_ms))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,details=details,seed=a.seed,arm=cfg['arm'],fixture_sha256=a.fixture_sha,
                      weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),timing=actual,alignment_diagnostic=comparison,
                      cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
                      methodology='counted recurrent hooks, fixed raw-only argmax, static prediction parity; known-depth and arithmetic offline only'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--temporal-anchor',action='store_true')
    modes.add_argument('--temporal-precedence',action='store_true')
    modes.add_argument('--temporal-equivariance',action='store_true')
    modes.add_argument('--temporal-event-op',action='store_true')
    modes.add_argument('--augmented-foil',action='store_true')
    p.add_argument('--aligned-js',action='store_true')
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
