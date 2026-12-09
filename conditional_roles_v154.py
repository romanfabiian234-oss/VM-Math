"""Identify numeric roles before an exact condition interpreter; no learned arithmetic claim."""
import argparse
from collections import Counter
import hashlib
import random
import re
import time
from pathlib import Path

import torch
from experiment_queue import atomic

TRAIN = [
    ('observed {v}', 'threshold {v}', 'serial {v}', 'observations conflict: {v} and {w}'),
    ('measured reading was {v}', 'limit was set to {v}', 'previous record id {v}', 'two measured readings, {v} versus {w}'),
    ('actual level came to {v}', 'required minimum is {v}', 'catalog entry {v}', 'actual level disputed: {v} or {w}'),
    ('the instrument read {v}', 'the cutoff was {v}', 'ticket no {v}', 'measurements disagree: {v} and {w}'),
]
HELD = [
    ('the reading from the probe: {v}', 'a threshold of {v} applies', 'on form {v}', 'one probe read {v} but another reported {w}'),
    ('the actual figure is {v} today', 'the minimum allowed is {v}', 'old sample tag {v}', 'the system logs both {v} and {w} as actual'),
    ('the measurement came in at {v}', 'use {v} as the cutoff', 'sheet number {v}', 'conflicting observations of {v} and {w}'),
    ('at {v}, the level was recorded', 'a limit of {v} is in effect', 'file index {v}', 'reports disagree on the measured level: {v} or {w}'),
]
TOKEN = re.compile(r'[a-z]+|\d+|[.!,:]')
WIDTH = 192
STEPS = 240

def data(held):
    rng = random.Random(59091 if held else 37019)
    records = []
    for family, (obs, cut, junk, clash) in enumerate(HELD if held else TRAIN):
        for group in range(8 if held else 25):
            t = rng.randrange(1000, 10000) if held else rng.randrange(100, 900)
            offset = rng.randint(1, 20)
            d = t + 43
            for case, v in enumerate((t-offset, t+offset, t, None, t)):
                pair = [(cut.format(v=t), ('t',)), (junk.format(v=d), ('d',))]
                if case == 4:
                    pair.append((clash.format(v=v,w=v+offset), ('c','c')))
                elif v is not None:
                    pair.append((obs.format(v=v), ('o',)))
                else:
                    pair.append(('No reading is available', ()))
                for swap in (False, True):
                    clauses = pair[::(-1 if swap else 1)]
                    fields = [r for _, roles in clauses for r in roles]
                    targets = (fields.index('o')+1 if 'o' in fields else 0, fields.index('t')+1)
                    signed = None if case >= 3 else int(v >= t)
                    records.append(('. '.join(sentence for sentence,_ in clauses), targets, signed, (family,group), case, swap))
    return records

def stable(s):
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], 'little') % WIDTH

def tensor(rows, arm):
    features = torch.zeros(len(rows), 5, WIDTH)
    mask = torch.zeros(len(rows), 5, dtype=torch.bool)
    yy, values = [], []
    for i,(text,targets,*_) in enumerate(rows):
        tokens = TOKEN.findall(text.lower())
        numeric = [j for j,t in enumerate(tokens) if t.isdigit()]
        vals = [None]+[int(tokens[j]) for j in numeric]
        values.append(vals)
        yy.append(targets)
        mask[i,:len(vals)]=True
        for k in range(len(vals)):
            for key in (f'index:{k}', f'count:{len(vals)}'):
                features[i,k,stable(key)] += 1
            if k and arm=='local':
                j=numeric[k-1]
                left=j-1
                while left>=0 and tokens[left]!='.' and j-left<=6:
                    if tokens[left].isalpha():
                        features[i,k,stable('L:'+tokens[left])] += 1
                    left-=1
                right=j+1
                while right<len(tokens) and tokens[right]!='.' and right-j<=6:
                    if tokens[right].isalpha():
                        features[i,k,stable('R:'+tokens[right])] += 1
                    right+=1
            if not k and arm=='local':
                for key in set(t for t in tokens if t.isalpha()):
                    features[i,k,stable('G:'+key)] += 1
    return features, mask, torch.tensor(yy), values

def net():
    return torch.nn.Sequential(torch.nn.Linear(WIDTH,20),torch.nn.Tanh(),torch.nn.Linear(20,2))

def scores(model,x,m):
    return model(x).masked_fill(~m[:,:,None], -1e9)

def t_save(path, obj):
    temp=path.with_suffix('.tmp')
    torch.save(obj,temp)
    temp.replace(path)

def fit(a):
    start=time.process_time()
    torch.manual_seed(a.seed)
    model=net()
    opt=torch.optim.AdamW(model.parameters(),lr=.02)
    x,m,y,_=tensor(data(False),a.arm)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    ck=a.out.parent/'resume.pt'
    first=0
    g=torch.Generator().manual_seed(a.seed+39)
    contract=dict(arm=a.arm,seed=a.seed,steps=STEPS,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if a.resume:
        old=torch.load(ck,weights_only=True)
        if old['contract']!=contract:raise ValueError('changed checkpoint contract')
        model.load_state_dict(old['model']);opt.load_state_dict(old['optimizer']);g.set_state(old['rng']);first=old['step']
    for step in range(first+1,STEPS+1):
        b=torch.randint(len(x),(48,),generator=g)
        loss=torch.nn.functional.cross_entropy(scores(model,x[b],m[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step%80==0:
            t_save(ck,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=g.get_state(),step=step,contract=contract))
    w=a.out.parent/'weights.pt'
    t_save(w,model.state_dict())
    atomic(a.out,dict(fit_rows=len(x),parameters=sum(p.numel() for p in model.parameters()),weights_sha256=hashlib.sha256(w.read_bytes()).hexdigest(),cpu_seconds=time.process_time()-start,contract=contract))

def evaluate(a):
    rows=data(True)
    results={}
    for arm in ('position','local'):
        x,m,y,values=tensor(rows,arm)
        for seed in (37,83):
            folder=a.state/f'v154-roles-{arm}-{seed}'
            w=folder/'weights.pt'
            import json
            if hashlib.sha256(w.read_bytes()).hexdigest()!=json.loads((folder/'result.json').read_text())['weights_sha256']:
                raise ValueError('weight digest mismatch')
            model=net().eval();model.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode(): predictions=scores(model,x,m).argmax(1).tolist()
            c=Counter(); groups={}
            for row,(o,t),vals in zip(rows,predictions,values,strict=True):
                _,target,answer,group,case,swapped=row
                actual=None if not o or not t else int(vals[o]>=vals[t])
                ok=(o,t)==target
                c['roles_exact']+=ok
                c['branch_exact']+=actual==answer
                c['answer_exact']+=(None if actual is None else (12 if actual else 4))==(None if answer is None else (12 if answer else 4))
                c[f'case_{case}_total']+=1
                c[f'case_{case}_roles']+=ok
                c[f'case_{case}_branch']+=actual==answer
                c['reversed_roles_exact']+=swapped and ok
                c['unwarranted_abstain']+=case<3 and actual is None
                groups[group]=groups.get(group,True) and ok
            results[f'{arm}-{seed}']=dict(c,all_ten_roles=sum(groups.values()),groups=len(groups))
    gain=min(results[f'local-{s}']['roles_exact']-results[f'position-{s}']['roles_exact'] for s in (37,83))
    atomic(a.out,dict(rows=len(rows),minimum_gain=gain,results=results,
                      held_sha256=hashlib.sha256(repr(rows).encode()).hexdigest(),
                      scope='authored template holdout; shared numeric detection; exact comparator and fixed output branches'))
    
def diag(a):
    import json
    rec=json.loads((a.state/'v155-roles-held.json').read_text())
    summary={}
    for key,r in rec['results'].items():
        summary[key]={'miss_or_conflict':sum(r[f'case_{i}_total']-r[f'case_{i}_branch'] for i in (3,4)),
                      'known_branch_errors':sum(r[f'case_{i}_total']-r[f'case_{i}_branch'] for i in (0,1,2)),
                      'missed_exact_groups':r['groups']-r['all_ten_roles']}
    atomic(a.out,dict(summary=summary,scope='decomposition only, no held tuning or new fits'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--state',type=Path,required=True)
    p.add_argument('--mode',choices=('fit','eval','diag'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    p.add_argument('--seed',type=int,choices=(37,83));p.add_argument('--arm',choices=('local','position'))
    p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    {'fit':fit,'eval':evaluate,'diag':diag}[a.mode](a)
