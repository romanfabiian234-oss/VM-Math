"""Fit four sign calibration scalars on original DEV, then compare sealed stories."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from experiment_queue import atomic


def run(a):
    import torch
    from audit_neural_transfer_story import physical
    from audit_neural_transfer_story_local import assess_local
    from neural_transfer_story_antisymmetric import collate,choose
    from neural_transfer_story_factorized import compose_role_logits
    from neural_transfer_story import execute_plan
    from neural_transfer_sign_calibration import fit,apply
    from train_neural_transfer_story_raw_pairs_v16 import load_model
    from train_neural_hidden_rule_ordinal_atoms import load_model as load_executor
    from vm_transfer_sign_calibration_data import calibration_rows
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    router,cfg=load_model(a.weights);numerical,left=load_executor(a.executor)
    if cfg['seed']!=a.seed or left['seed']!=a.seed:raise ValueError('seed mismatch')
    dev=list(calibration_rows(a.seed,parents=a.dev_parents))
    if len(dev)!=2*a.dev_parents or len({i['text'] for i in dev})!=len(dev):
        raise ValueError('unexpected development calibration cohort')
    dev_digest=sha256(json.dumps(dev,sort_keys=True,separators=(',',':')).encode()).hexdigest()

    def raw_only(text):
        with torch.inference_mode():
            batch=collate([text])
            pred=router(**batch)
        return {k:v.clone() for k,v in pred.items()},batch['num_mask'].clone()

    # All DEV forwards are raw-only; calibration labels are coordinates used after the forwards.
    observed=[raw_only(row['text'])[0]['sign_logits'][0] for row in dev]
    signs=[];targets=[]
    for row,raw in zip(dev,observed,strict=True):
        p=row['plan']
        if p is None:continue
        for pos,sign in ((p[2],p[1]),(p[4],p[3])):
            signs.append(raw[pos]);targets.append(sign+1)
    if min(Counter(targets)[v] for v in range(3))<12:raise ValueError('calibration class underrepresented')
    cal_c,cal_w=process_time(),perf_counter()
    params=fit(torch.stack(signs),torch.tensor(targets),labels_signed=False)
    fit_cpu,fit_wall=process_time()-cal_c,perf_counter()-cal_w
    # Fit is frozen before any held inference. Reject duplicate raw rows across boundaries.
    data=a.fixture.read_bytes()
    if sha256(data).hexdigest()!=a.fixture_sha:raise ValueError('fixture seal differs')
    held=json.loads(data)['rows']
    if len(held)!=40 or {x['text'] for x in held}&{x['text'] for x in dev}:
        raise ValueError('fit/evaluation boundary differs')
    logged={}
    alloc_start=perf_counter()
    for row in held:
        text,nums=physical(row)
        pred,mask=raw_only(text)
        logged[text]=(pred,mask,len(nums),nums)
    model_wall=perf_counter()-alloc_start

    def make(variant):
        def score(text,*,require_answerable):
            pred,mask,n,_=logged[text]
            if variant:
                mapped=apply(pred['sign_logits'],params)
                replace=compose_role_logits(pred['membership_logits'],mapped,mask)
                pred={**pred,'role_logits':replace}
            return choose(pred,num_count=n,require_answerable=require_answerable)
        return score
    def exe(text,plan):return execute_plan(numerical,text,plan)
    before=assess_local(held,make(False),exe)
    after=assess_local(held,make(True),exe)
    result={}
    for mode,variant,story in [('raw',False,before),('calibrated',True,after)]:
        cells=Counter();pairs=defaultdict(list);nll=0.
        for row in held:
            p=row['plan']
            if p is None:continue
            pred,_,_,nums=logged[row['text']]
            scores=pred['sign_logits'][0]
            mapped=apply(scores,params) if variant else scores
            pm=mapped.log_softmax(-1)
            info={}
            for pos,sign in ((p[2],p[1]),(p[4],p[3])):
                idx=int(pm[pos].argmax())-1
                info[pos]=(sign,idx,float(pm[pos,2]-pm[pos,0]))
                nll-=float(pm[pos,sign+1])
                cells.update(total_signs=1,exact_signs=idx==sign,truth_zero=sign==0,
                             correct_zero=idx==sign==0)
            pairs[row['parent']].append(info)
        for duo in pairs.values():
            if len(duo)!=2:raise ValueError('invalid held supported pair inventory')
            x,y=duo
            for pos in x.keys()&y.keys():
                a0,b0,m=x[pos];a1,b1,n=y[pos]
                if a0==-a1 and a0!=0:
                    cells.update(flip_total=1,both_flip_correct=a0==b0 and a1==b1,
                                 flip_margin_moved=bool((n-m)*(a1-a0)>0))
        result[mode]=dict(story=story['results']['total'],complete_pairs=story['complete_pairs'],
                          sign_diagnostic=dict(**cells,mean_log_loss=nll/cells['total_signs']),
                          raw_details=story['details'])
    if result['raw']['story']['false_accept']<0 or len(logged)!=40:
        raise ValueError('unexpected held result')
    scale=params.tolist() if isinstance(params,torch.Tensor) else params
    fields=dict(results=result,params=scale,seed=a.seed,arm=cfg['arm'],dev_examples=len(dev),
        signed_dev=Counter(targets),dev_sha256=dev_digest,fixture_sha256=a.fixture_sha,
        fit_cpu_seconds=fit_cpu,fit_wall_seconds=fit_wall,raw_forward_wall_seconds=model_wall,
        weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,
        wall_seconds=perf_counter()-w,methodology='four scalars fit on original DEV only; sign scores alone change, all decoder rules and refusal logits frozen')
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,fields)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--dev-parents',type=int,default=128)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--executor',type=Path,required=True)
    p.add_argument('--fixture',type=Path,required=True)
    p.add_argument('--fixture-sha',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
