"""Portable edge-only mechanism stress. All rows are authored synthetic.
Count an underlying pair as robust only if BOTH directions work for ALL
four combinations of left/right neutral anchor order. Repeated views are
not independent trials. No numerical values reach the learned network.
"""
from collections import Counter
from itertools import product
import numpy as np
import torch
from torch.nn import functional as F
import d12xa_balanced_links as L
A=L.A;O=L.O;B=A.B
ARMS=(('bare','full'),('bare','flags'),('neutral','full'),('balanced','flags'),('balanced','permuted'),('balanced','full'))
def fit(rows,channel,seed):
    data=L.pack([r['t']for r in rows],channel)
    y=torch.tensor([r['label']for r in rows])
    torch.manual_seed(seed)
    model=O.Pointer(data[0].shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.006,weight_decay=.02)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=O.STEPS,eta_min=.0004)
    losses=[]
    for _ in range(O.STEPS):
        opt.zero_grad(set_to_none=True)
        z,_=model(*data)
        loss=F.cross_entropy(z,y)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step();scheduler.step();losses.append(float(loss.detach()))
    return model.eval(),losses
def views():
    panels={'bare':A.records(A.DEV),'neutral':L.build(A.DEV,'neutral')}
    for l,r in product((0,1),repeat=2):
        panels[f'balanced_{l}{r}']=L.build(A.DEV,'balanced',l,r)
    return panels
@torch.inference_mode()
def forecasts(models,rows,channel):
    inputs=L.pack([r['t']for r in rows],channel)
    p=np.mean([m(*inputs)[0].softmax(1).numpy()for m in models],0)
    return [O.output(z,r['ns'])for z,r in zip(p,rows,strict=True)]
def measure(models,panels,channel):
    by={};passes=[];values=[]
    for k,rows in panels.items():
        pred=forecasts(models,rows,channel)
        hits=np.array([int(y==r['label'])for r,y in zip(rows,pred)])
        both=hits.reshape(-1,2).min(1)
        by[k]=dict(correct=int(hits.sum()),complete=int(both.sum()))
        if k.startswith('balanced_'):
            passes.append(both);values.append(pred)
    return dict(panels=by,robust=int(np.min(passes,0).sum()),
        invariant=int((np.array(values)==values[0]).all(0).sum()),digest=B.fingerprint(values))
def experiment(progress=None):
    pre=L.verify();panels=views();score={};logs=[]
    for scenario,channel in ARMS:
        train=L.build(A.TRAIN,scenario);models=[]
        for seed in O.SEEDS:
            net,h=fit(train,channel,seed);models.append(net)
            logs.append(dict(mode=scenario,channel=channel,seed=seed,history=B.fingerprint(h)))
            if progress is not None:progress(logs)
        key=scenario+'_'+channel
        score[key]=measure(models,panels,channel)
        if channel=='flags':assert all(v['complete']==0 for k,v in score[key]['panels'].items()if k.startswith('balanced_'))
        if channel=='full'and scenario=='balanced':
            for ablation in ('flags','permuted','edges'):
                score['test_only_'+ablation]=measure(models,panels,ablation)
    primary=score['balanced_full'];alt=[score[k]for k in ('bare_full','neutral_full','balanced_flags','balanced_permuted','test_only_flags','test_only_permuted')]
    gate=primary['robust']>=24 and primary['panels']['bare']['complete']>=28 and all(primary['robust']>=r['robust']+8 for r in alt)
    return dict(route='held_styles_link_intervention',steps=len(logs)*O.STEPS,pre=pre,logs=logs,measurements=score,gate=bool(gate),
         scope='This is a controlled representation/learning diagnostic on authored data. Same 32 contrasts, four order views; robust count out of 32, not 128. Reversal changes only mention edges in balanced pairs. Test_only entries intervene on a single frozen model. Admission requires >=24 robust and +8 vs controls, >=28 original style pairs. No natural-language superiority claim.')
if __name__=='__main__':
    import json
    torch.set_num_threads(2)
    print(json.dumps(experiment(),indent=2))
