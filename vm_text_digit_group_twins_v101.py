"""Original TRAIN-only target-group twins for the narrow textual number selector."""
from collections import Counter
from hashlib import sha256
import json
from random import Random

from vm_text_digit_selection_data_v99 import SCENES,RAW,batch as base_batch

MARKER=' If tied, use the earliest reading listed. '
SOURCE={scene[1]:(scene[3],scene[4]) for scene in SCENES}


def answer(values,eligible,intent):
    apply=max if intent else min
    sought=apply(x for x,ok in zip(values,eligible,strict=True) if ok)
    return next(i for i,(x,ok) in enumerate(zip(values,eligible,strict=True)) if ok and x==sought)


def twin(row):
    n=len(row['values']);active=sum(row['eligible'])
    if not 2<=active<=n-2:return None
    choices=SOURCE[row['domain']]
    g=row['group']; other=next((x for x in choices if x!=g),None)
    if g not in choices or other is None:raise ValueError('scene role drift')
    body,sep,ask=row['prompt'].partition(MARKER)
    if not sep or ask.count(g)!=1 or other in ask or g not in body or other not in body:
        raise ValueError('generated group contract drift')
    flip=[not x for x in row['eligible']]
    second=answer(row['values'],flip,row['intent'])
    if row['values'][row['answer_index']]==row['values'][second]:return None
    first=dict(row,prompt=body+sep+ask,pair_id=row['id'])
    second=dict(row,id=row['id']+'-flip',prompt=body+sep+ask.replace(g,other),group=other,eligible=flip,
                answer_index=second,pair_id=row['id'])
    a,b=first,second
    if a['answer_index']==b['answer_index'] or a['intent']!=b['intent'] or any(
        list(map(int,RAW.findall(x['prompt'])))!=x['values'] or answer(x['values'],x['eligible'],x['intent'])!=x['answer_index'] for x in (a,b)):
        raise ValueError('counterfactual proof failed')
    return a,b


def batch(seed,step,n):
    """Return adjacent twins; mix paired bodies, not twin positions, deterministically."""
    if type(n) is not int or n%2 or not 4<=n<=96:raise ValueError('require an even paired batch')
    out=[]
    for offset in range(4):
        for row in base_batch(seed,4*step+offset,n*2):
            t=twin(row)
            if t is not None:out.append(t)
        if len(out)>=n//2:break
    if len(out)<n//2:raise ValueError('two meaningful disjoint groups unavailable')
    rng=Random(f'vm-v101-group-twins/{seed}/{step}/{n}')
    rng.shuffle(out);chosen=out[:n//2]
    return [x for a,b in chosen for x in ((a,b) if rng.random()<.5 else (b,a))]


def audit(seed):
    rows=[r for i in range(24) for r in batch(seed,i,24)]
    assert all(a['pair_id']==b['pair_id'] and a['prompt'].partition(MARKER)[0]==b['prompt'].partition(MARKER)[0] and a['values']==b['values']
               and all(x!=y for x,y in zip(a['eligible'],b['eligible'],strict=True)) for a,b in zip(rows[::2],rows[1::2],strict=True))
    raw=json.dumps(rows,sort_keys=True,separators=(',',':')).encode()
    return dict(rows=len(rows),pairs=len(rows)//2,intents=Counter(r['intent'] for r in rows),domains=len(set(r['domain'] for r in rows)),
        sha256=sha256(raw).hexdigest(),source='Original synthetic TRAIN only; no held text seen.')
