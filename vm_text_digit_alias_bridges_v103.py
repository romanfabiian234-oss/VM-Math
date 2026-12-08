"""TRAIN-only matched explicit alias-bridge intervention over V101 group twins."""
from collections import Counter
from hashlib import sha256
import json
from random import Random
import re

from vm_text_digit_group_twins_v101 import MARKER,batch as source_batch
from vm_text_digit_selection_data_v99 import RAW

ALIASES=('Alder','Birch','Ceden','Dory','Elder','Flint','Grove','Hazel','Indigo',
         'Juniper','Kestrel','Larch','Marsh','Orchid','Pebble','Quartz','Rook',
         'Sorrel','Thorn','Umber','Violet','Wren','Yarrow','Zephyr')
STYLES=(
    "The key calls the {group} {alias}.",
    "Use {alias} as another name for the {group}.",
    "On the matching card, {alias} stands for the {group}.",
    "The {group} is tagged {alias} on the board.",
)
WORD=re.compile(r'[A-Za-z]+')
TOKEN=re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]")


def batch(seed,step,n,arm='active'):
    if arm not in ('active','control'):
        raise ValueError('unknown V103 arm')
    base=source_batch(seed,step,n)
    rng=Random(f'v103-alias-bridges/{seed}/{step}/{n}')
    marked=set(rng.sample(range(n//2),n//4))
    out=[]
    for k,(a,b) in enumerate(zip(base[::2],base[1::2],strict=True)):
        body,sep,_=a['prompt'].partition(MARKER)
        assert body==b['prompt'].partition(MARKER)[0] and sep
        if a['group']==b['group']:
            raise ValueError('expected two V101 group identities')
        vocabulary=set(w.lower() for w in WORD.findall(a['prompt']+' '+b['prompt']))
        aliases=rng.sample([a for a in ALIASES if a.lower() not in vocabulary],2)
        groups=sorted((a['group'],b['group']))
        relation=dict(zip(groups,aliases,strict=True))
        rng.shuffle(groups)
        definitions=[rng.choice(STYLES).format(group=g,alias=relation[g]) for g in groups]
        changed_body=body+' '+' '.join(definitions)
        for r in (a,b):
            prefix,sep,question=r['prompt'].partition(MARKER)
            group=r['group']
            if prefix!=body or question.count(group)!=1 or RAW.search(' '.join(definitions)):
                raise ValueError('changed numerical source, group query, or alias contract')
            changed=k in marked and arm=='active'
            if changed:
                question=question.replace(group,relation[group])
            text=changed_body+sep+question
            tokens=TOKEN.findall(text)
            if list(map(int,RAW.findall(text)))!=r['values'] or len(tokens)>192:
                raise ValueError('numeric inventory or tokenizer budget changed')
            out.append(dict(r,prompt=text, alias=relation[group], alias_bridge_selected=k in marked,
                            query_uses_alias=changed, alias_definitions=tuple((g,relation[g]) for g in groups)))
    return out


def audit(seed,steps=600,n=24):
    fingerprints=[sha256(),sha256()]
    counts=Counter(); domains=Counter(); positions=Counter()
    lengths=[]
    for step in range(1,steps+1):
        a,b=(batch(seed,step,n,arm) for arm in ('active','control'))
        for rows,dig in zip((a,b),fingerprints,strict=True):
            dig.update(json.dumps(rows,separators=(',',':'),sort_keys=True).encode())
        assert len({r['id'] for r in a})==n
        for r,c in zip(a,b,strict=True):
            assert all(r[k]==c[k] for k in r.keys()-{'prompt','query_uses_alias'})
            ra,_,rq=r['prompt'].partition(MARKER)
            ca,_,cq=c['prompt'].partition(MARKER)
            assert ra==ca
            expected=cq.replace(r['group'],r['alias']) if r['query_uses_alias'] else cq
            assert expected==rq and not c['query_uses_alias']
            lengths.extend(map(lambda v:len(TOKEN.findall(v)),(r['prompt'],c['prompt'])))
            counts['rows']+=1
            counts['active_aliased_rows']+=r['query_uses_alias']
            counts['different_prompt_rows']+=r['prompt']!=c['prompt']
            if r['query_uses_alias']:
                domains[r['domain']]+=1
                positions[(r['alias_definitions'][0][0]==r['group'])]+=1
        for x,y in zip(a[::2],a[1::2],strict=True):
            assert x['pair_id']==y['pair_id'] and x['alias_bridge_selected']==y['alias_bridge_selected']
    return dict(seed=seed,steps=steps,batch_size=n,counts=counts,token_min=min(lengths),token_max=max(lengths),
                treated_domain_counts=domains,correct_definition_print_first=positions[True],
                correct_definition_print_second=positions[False],paired_schedule_sha256=[d.hexdigest() for d in fingerprints])
