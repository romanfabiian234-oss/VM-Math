"""Learn where to cut frozen candidate rankings, using only synthetic TRAIN."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn

from learned_arithmetic_chain import save
from neural_alias_span_v107 import feature_rows
from neural_transfer_story import tokenize
from vm_text_digit_alias_bridges_v103 import batch


def evidence(scores):
    z, ix = scores.sort(descending=True, stable=True)
    n = z.numel()
    if n < 2 or not torch.isfinite(z).all():
        raise ValueError("need two or more finite candidate scores")
    k = torch.arange(1, n, dtype=z.dtype)
    gap = z[:-1] - z[1:]
    width = z[0] - z[-1]
    features = torch.stack((z[:-1], z[1:], gap, gap / width.clamp_min(1e-6),
                            k / n, torch.full_like(k, n / 10), z[0].expand_as(k),
                            z[-1].expand_as(k), z.cumsum(0)[:-1] / k,
                            (z.sum() - z.cumsum(0)[:-1]) / (n-k)), -1)
    return features, ix, gap.gt(0)


def choose(ix, allowed, k):
    selected = torch.zeros_like(ix, dtype=torch.bool)
    if 0 < k < len(ix) and bool(allowed[k-1]):
        selected[ix[:k]] = True
    return selected


def source(path):
    head = nn.Sequential(nn.Linear(6,8),nn.Tanh(),nn.Linear(8,1))
    with np.load(path, allow_pickle=False) as f:
        head.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
    return head.eval().requires_grad_(False)


@torch.no_grad()
def score(head, prompt):
    return head(torch.tensor(feature_rows(prompt, True, True), dtype=torch.float32)).flatten()


def validate(rows):
    if len(rows)<24 or len({r['id'] for r in rows})!=len(rows):
        raise ValueError('undersized panel or duplicate rows')
    groups=defaultdict(list)
    for r in rows:
        t, nums, *_ = tokenize(r['prompt'])
        values=[int(t[i]) for i in nums]
        truth=r['eligible']
        if (values!=r['values'] or len(truth)!=len(values) or
            not all(type(x) is bool for x in truth) or not 0<sum(truth)<len(values) or
            r['intent'] not in (0,1)):
            raise ValueError('invalid physical inventory or gold group')
        eligible=[i for i,v in enumerate(truth) if v]
        answer=(max if r['intent'] else min)(eligible,key=values.__getitem__)
        if answer!=r['answer_index']:
            raise ValueError('wrong gold answer')
        if r.get('pair_id'):
            groups[r['pair_id']].append(r)
    if not groups or sum(map(len,groups.values()))!=len(rows):
        raise ValueError('missing complete pairs')
    for pair in groups.values():
        if len(pair)!=2 or pair[0]['values']!=pair[1]['values'] or all(
            pair[0][k]==pair[1][k] for k in ('eligible','intent')):
            raise ValueError('invalid controlled contrast')


def global_threshold(head, seed):
    s,t=[],[]
    for step in range(601,649):
        for r in batch(seed,step,24,'active'):
            z=score(head,r['prompt'])
            s.append(torch.nn.functional.pad(z,(0,12-z.numel()),value=-torch.inf))
            t.append(torch.nn.functional.pad(torch.tensor(r['eligible']),(0,12-z.numel()),value=False))
    s,t=torch.stack(s),torch.stack(t)
    valid=s[torch.isfinite(s)]
    thresholds=torch.cat((torch.tensor([0.]),torch.quantile(valid,torch.linspace(0,1,129)).unique()))
    exact=torch.stack([(s.ge(x)==t).all(-1).sum() for x in thresholds])
    return float(thresholds[exact.argmax()])


@torch.no_grad()
def evaluate(rows, ranker, boundary, threshold):
    validate(rows)
    stats=defaultdict(Counter)
    pairs=defaultdict(list)
    k_hist=Counter()
    for r in rows:
        z=score(ranker,r['prompt'])
        x,ix,ok=evidence(z)
        t=torch.tensor(r['eligible'])
        picked=int(boundary(x).flatten().argmax())+1
        k_hist[(int(t.sum()),picked)]+=1
        variants=dict(fixed=z.ge(0),global_train_only=z.ge(threshold),
                      learned=choose(ix,ok,picked),oracle_size=choose(ix,ok,int(t.sum())))
        row={}
        for k,p in variants.items():
            # Gold comparison direction is supplied here only to isolate grounding.
            inds=p.nonzero().flatten().tolist()
            answer=(max if r['intent'] else min)(inds,key=r['values'].__getitem__) if inds else None
            row[k]=dict(rows=1,exact=int(torch.equal(p,t)),size_correct=int(int(p.sum())==int(t.sum())),
                        empty=int(not bool(p.any())),answer_given_gold_intent=int(answer==r['answer_index']),
                        false_positive=int((p & ~t).sum()),false_negative=int((~p & t).sum()))
            stats[k].update(row[k])
        pairs[r['pair_id']].append(row)
    for a,b in pairs.values():
        for k in a:
            stats[k].update(pairs=1,both_exact=int(a[k]['exact'] and b[k]['exact']))
    return dict(metrics=stats,size_confusion={f'{a}->{b}':n for (a,b),n in sorted(k_hist.items())})


def run(a):
    cpu,wall=process_time(),perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    frozen=source(a.weights)
    head=nn.Sequential(nn.Linear(10,12),nn.Tanh(),nn.Linear(12,1))
    opt=torch.optim.AdamW(head.parameters(),lr=.01)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/'resume.pt'
    digest=lambda p:sha256(Path(p).read_bytes()).hexdigest()
    cfg=dict(seed=a.seed,steps=300,train_steps=[301,600],calibration_steps=[601,648],
             code_sha256=digest(__file__),frozen_sha256=digest(a.weights),
             features_sha256=digest(Path(__file__).with_name('neural_alias_span_v107.py')))
    written=0
    if a.resume and ck.exists():
        v=torch.load(ck,weights_only=True)
        if v['config']!=cfg:
            raise ValueError('changed resume config')
        written=v['step']
        head.load_state_dict(v['model'])
        opt.load_state_dict(v['optimizer'])
    elif ck.exists():
        raise FileExistsError(ck)
    ks=Counter()
    for step in range(1,301):
        rows=batch(a.seed,step+300,24,'active')
        ks.update(sum(r['eligible']) for r in rows)
        if step<=written:
            continue
        ys=[]
        for r in rows:
            z=score(frozen,r['prompt'])
            feat,_,_=evidence(z)
            k=sum(r['eligible'])
            ys.append(-head(feat).flatten().log_softmax(dim=0)[k-1])
        loss=torch.stack(ys).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError('nonfinite boundary loss')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%50==0:
            save(ck,dict(config=cfg,step=step,model=head.state_dict(),optimizer=opt.state_dict()))
    threshold=global_threshold(frozen,a.seed)
    w=a.out/'weights.npz'
    with w.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**{k:v.detach().numpy() for k,v in head.state_dict().items()})
    w.with_suffix('.tmp').replace(w)
    out=dict(config=cfg,start_step=written,train_size_histogram=ks,
             train_only_global_threshold=threshold,weights_sha256=digest(w),
             parameters=sum(p.numel() for p in head.parameters()),
             cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    target=a.out/'fit.json'
    target.with_suffix('.tmp').write_text(json.dumps(out,indent=2)+'\n')
    target.with_suffix('.tmp').replace(target)


def report(a):
    torch.set_num_threads(1)
    raw=a.panel.read_bytes()
    if sha256(raw).hexdigest()!=a.seal:
        raise ValueError('fixture failed sealed SHA-256 check')
    fit=json.loads((a.out/'fit.json').read_bytes())
    if sha256(a.weights.read_bytes()).hexdigest()!=fit['config']['frozen_sha256']:
        raise ValueError('ranker SHA mismatch')
    if sha256((a.out/'weights.npz').read_bytes()).hexdigest()!=fit['weights_sha256']:
        raise ValueError('learned boundary SHA mismatch')
    boundary=nn.Sequential(nn.Linear(10,12),nn.Tanh(),nn.Linear(12,1))
    with np.load(a.out/'weights.npz', allow_pickle=False) as f:
        boundary.load_state_dict({k:torch.from_numpy(f[k]) for k in f.files},strict=True)
    rows=json.loads(raw)['items']
    result=evaluate(rows,source(a.weights),boundary.eval(),fit['train_only_global_threshold'])
    receipt=a.out/f'eval-{a.panel.stem}.json'
    if receipt.exists():
        raise FileExistsError(receipt)
    receipt.write_text(json.dumps(dict(fit,fixture_sha256=a.seal,**result),indent=2)+'\n')
    print(receipt)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',type=int,required=True,choices=(37,83))
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--panel',type=Path)
    p.add_argument('--seal')
    a=p.parse_args()
    if a.panel is None:
        run(a)
    else:
        report(a)
