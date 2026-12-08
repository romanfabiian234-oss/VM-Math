"""V107: matched scratch candidate heads for local rather than clause-wide links."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from learned_arithmetic_chain import save
from neural_text_alias_twohop_v104 import _clauses
from neural_transfer_story import tokenize
from vm_text_digit_alias_bridges_v103 import batch

RADII = (2, 4, 8, 16, 32, math.inf)


FUNCTION_WORDS = frozenset("a an and are as at be been being but by did do does for from had has have in into is it its of on or that the their there they this those to under was were what when where which who will with would".split())


def feature_rows(text, local, drop_function_words=False):
    tokens, nums, _, q0, _ = tokenize(text)
    clauses, where = _clauses(tokens[:q0])
    numbered = {where[p] for p in nums if p < q0}
    q = {w for w in tokens[q0:] if w.isalpha()}
    sets = [{w for w in c if w.isalpha()} for c in clauses]
    if drop_function_words:
        q -= FUNCTION_WORDS
        sets = [words - FUNCTION_WORDS for words in sets]
    df = Counter(w for s in sets for w in s)
    positions = [defaultdict(list) for _ in clauses]
    for m, clause in zip(positions, clauses, strict=True):
        for j, word in enumerate(clause):
            if word.isalpha():
                m[word].append(j)
    out = []
    for p in nums:
        score = [0.] * len(RADII)
        if p < q0:
            src = sets[where[p]]
            for i, mid in enumerate(sets):
                if i in numbered:
                    continue
                # Require different words for each hop, downweight common words,
                # and compare only the nearest positions of the two witnesses.
                for a in (q - src) & mid:
                    for b in (src - q) & mid:
                        d = min(abs(x-y) for x in positions[i][a] for y in positions[i][b])
                        rarity = 1. / math.sqrt(df[a] * df[b])
                        for j, radius in enumerate(RADII):
                            value = rarity * (math.exp(-max(d-1, 0)/radius) if local else 1.)
                            score[j] = max(score[j], value)
        out.append(score)
    return out


def corpus(rows, local, drop_function_words=False):
    return (
        torch.tensor([v for r in rows for v in feature_rows(r['prompt'],local,drop_function_words)],dtype=torch.float32),
        torch.tensor([v for r in rows for v in r['eligible']],dtype=torch.float32),
    )


def evaluate(rows, head, local, drop_function_words=False):
    stats = Counter()
    paired = defaultdict(list)
    for r in rows:
        f = torch.tensor(feature_rows(r['prompt'],local,drop_function_words))
        t = torch.tensor(r['eligible'],dtype=torch.bool)
        positives, negatives = t.nonzero().flatten(), (~t).nonzero().flatten()
        assert len(positives) and len(negatives) and len(f)==len(t)
        # This diagnostic is threshold-free and explicitly not end-to-end math.
        score = head(f).flatten()
        separable = bool(score[positives].min() > score[negatives].max())
        exact = torch.equal(score.ge(0),t)
        stats.update(rows=1, strict_separation=separable, exact_group=exact,
                     tied_at_boundary=bool(score[positives].min()==score[negatives].max()),
                     predicted_empty=not bool(score.ge(0).any()))
        if r.get('pair_id'):
            paired[r['pair_id']].append((separable,exact))
    for record in paired.values():
        assert len(record)==2
        stats.update(pairs=1,both_separable=all(x[0] for x in record),
                     both_exact_groups=all(x[1] for x in record))
    return dict(stats)


def run(a):
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    local=a.arm=='local'
    start, cpu=perf_counter(),process_time()
    model=nn.Sequential(nn.Linear(len(RADII),8),nn.Tanh(),nn.Linear(8,1))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.015)
    a.out.mkdir(parents=True,exist_ok=True)
    check=a.out/'resume.pt'
    digest=sha256(Path(__file__).read_bytes()).hexdigest()
    cfg=dict(arm=a.arm,seed=a.seed,steps=a.steps,code_sha256=digest,
             drop_function_words=a.drop_function_words,
             generator_sha256=sha256(Path('vm_text_digit_alias_bridges_v103.py').read_bytes()).hexdigest())
    after=0
    if check.exists():
        if not a.resume:
            raise FileExistsError(check)
        ck=torch.load(check,map_location='cpu',weights_only=True)
        if ck['config']!=cfg:
            raise ValueError('resume config mismatch')
        after=ck['step']
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
    for step in range(after+1,a.steps+1):
        rows=batch(a.seed,step,24,'active')
        x,y=corpus(rows,local,a.drop_function_words)
        loss=binary_cross_entropy_with_logits(model(x).flatten(),y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step%50==0 or step==a.steps:
            save(check,dict(config=cfg,step=step,model=model.state_dict(),optimizer=optimizer.state_dict()))
    w=a.out/'weights.npz'
    with w.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f,**{k:t.detach().numpy() for k,t in model.state_dict().items()})
    w.with_suffix('.tmp').replace(w)
    metrics={}
    for f in a.fixture:
        raw=f.read_bytes()
        with torch.inference_mode():
            metrics[f.name]=dict(sha256=sha256(raw).hexdigest(),
                                 **evaluate(json.loads(raw)['items'],model,local,a.drop_function_words))
    result=dict(config=cfg,initial_step=after,parameters=sum(p.numel() for p in model.parameters()),
                result=metrics,weights_sha256=sha256(w.read_bytes()).hexdigest(),
                cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-start,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    p=a.out/'result.tmp'
    p.write_text(json.dumps(result,indent=2)+'\n')
    p.replace(a.out/'result.json')
    print(json.dumps(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm',required=True,choices=('local','clause'))
    p.add_argument('--seed',required=True,type=int,choices=(37,83))
    p.add_argument('--steps',default=300,type=int,choices=(100,200,300))
    p.add_argument('--fixture',required=True,nargs='+',type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--drop-function-words',action='store_true')
    run(p.parse_args())
