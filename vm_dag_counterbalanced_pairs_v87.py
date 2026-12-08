"""Original same-question TRAIN pairs: moving role labels swaps numeric pointers."""
from collections import Counter
from hashlib import sha256
from operator import add, mul, sub
from random import Random
import json
import re

from vm_gsm8k_two_step_plan_data import TOKEN

OP={'+':add,'-':sub,'*':mul}
VEC=tuple(OP)
SCENES=(
    ('print room','desk','sheets','paper','foil'),
    ('workroom','shelf','tiles','floor','wall'),
    ('market stall','tray','bundles','garden','patio'),
    ('art club','drawer','stencils','studio','foyer'),
    ('sewing room','rack','spools','trim','lining'),
    ('stationery shop','bin','clips','office','lobby'),
    ('library annex','cart','folders','archive','reading'),
    ('packing shed','bench','labels','courier','pickup'),
    ('tool room','bucket','washers','assembly','repair'),
)
MARK=re.compile(r'<(\d)>')
DIGIT=re.compile(r'[0-9]+')


def training_rows(seed,parents=216):
    if type(parents) is not int or not 18<=parents<=432 or parents%18:
        raise ValueError('parents must be a multiple of 18')
    rng=Random(f'vm-v87-role-swaps/{seed}')
    rows=[]
    for parent in range(parents):
        depth=2+parent%3
        pivot=(parent//3)%depth
        mode=(parent//9)%2 if depth>2 and pivot!=depth-1 else 0
        scene,place,unit,needed,other=SCENES[(parent//6+parent)%len(SCENES)]
        ops=[VEC[(parent//3+j+parent//18)%3] for j in range(depth)]
        named_slot='1' if pivot==0 else str(pivot+1)
        foil_slot=str(depth+1)
        # Clauses report original balances and adjustments separately. A label only
        # selects one of the two supplied quantities for the specified stage.
        phrases={0:f'The {scene} began with <0> {unit} on its {place}.'}
        for k in range(depth):
            slot=str(k+1)
            root=k==depth-1
            if mode and root:
                continue
            alias=('pickup','packing','inspection','dispatch')[k]
            source=f'the {place}' if not mode or k==0 else 'the reserve'
            if mode and k==1:
                phrases[depth+2]=f'The reserve started with <{depth+2}> {unit}.'
            act={'+' : f'{source} gained', '-' : f'{source} sent away', '*' : f'each {unit[:-1]} from {source} was exchanged for'}[ops[k]]
            if slot==named_slot:
                change={'+' : 'added that many', '-' : 'sent that many away', '*' : f'exchanged each {unit[:-1]} there for that many'}[ops[k]]
                phrases[k+1]=f'At {alias}, the {needed} line showed <{slot}> {unit}, while the {other} line showed <{foil_slot}> {unit}. The {scene} used the {needed} line for {source} and {change}.'
            else:
                phrases[k+1]=f'At {alias}, {act} <{slot}> {unit}.'
        if mode:
            # Independent tray/reserve calculations, with disjoint known starts.
            # For depth4 the second reserve update occurs after the first.
            question=f'How many {unit} were on the {place} and in the reserve altogether at the end?'
        elif parent%2:
            question=f'What was the final number of {unit} on the {place}?'
        else:
            question=f'How many {unit} remained on the {place} after those changes?'
        if parent//3%2:
            tmpl=' '.join(v for k,v in sorted(phrases.items(), key=lambda kv:(kv[0]!=0,kv[0]==depth+2,-kv[0])))
            # Reverse mentions but explicitly preserve process order.
            tmpl='The order was opening, pickup, packing, inspection, then dispatch. '+tmpl
        else:
            tmpl=' '.join(v for k,v in sorted(phrases.items(),key=lambda kv:(kv[0]!=0,kv[0]!=depth+2,kv[0])))
        positions=[int(m[1]) for m in MARK.finditer(tmpl)]
        if len(positions)!=len(set(positions)) or int(foil_slot) not in positions:
            raise ValueError('invalid role pair physical inventory')
        slots={v:i for i,v in enumerate(positions)}
        def calculate(vals,variant):
            path=[];trace=[]
            for k in range(depth):
                if mode and k==depth-1:
                    l=('step',0); r=('step',k-1); op='+'
                else:
                    raw_slot=depth+1 if k==pivot and variant else k+1
                    l=('raw',slots[depth+2 if mode and k==1 else 0]) if k==0 or mode and k==1 else ('step',k-1)
                    r=('raw',slots[raw_slot]); op=ops[k]
                def value(ref):
                    return vals[positions[ref[1]]] if ref[0]=='raw' else trace[ref[1]]
                trace.append(OP[op](value(l),value(r)))
                path.append(dict(op=op,left=l,right=r))
            return path,trace
        for attempt in range(4_000):
            vals=dict(zip(positions,rng.sample(range(2,15 if attempt%2 else 20),len(positions)),strict=True))
            p=[calculate(vals,v) for v in (0,1)]
            if p[0][1][-1]==p[1][1][-1] or any(not 0<n<=127 for _,trace in p for n in trace):
                continue
            break
        else:
            raise ValueError(f'insufficient positive distinct pairs at {parent}')
        signed=MARK.sub(lambda m:str(vals[int(m[1])]),tmpl)
        for v,(path,trace) in enumerate(p):
            body=signed
            if v:
                src=f'the {needed} line showed'; dst=f'the {other} line showed'
                body=body.replace(src,'<role swap>').replace(dst,src).replace('<role swap>',dst)
            prompt=body+' '+question
            matches=[(i,m.span()) for i,m in enumerate(TOKEN.finditer(prompt)) if DIGIT.fullmatch(m[0])]
            assert len(matches)==len(positions)
            pair_id=f'original-v87-{seed}-{parent:04}'
            rows.append(dict(id=f'{pair_id}-{v}',pair_id=pair_id,prompt=prompt,path=path,trace=trace,answer=trace[-1],
                             numeric_token_indices=[m[0] for m in matches],numeric_char_spans=[m[1] for m in matches],
                             family='independent_join' if mode else 'serial',changed_step=pivot))
        verify_pair(*rows[-2:])
    if len({r['prompt'] for r in rows})!=len(rows):
        raise ValueError('duplicate training text')
    return rows


def verify_pair(a,b):
    if a['pair_id']!=b['pair_id'] or a['answer']==b['answer'] or a['changed_step']!=b['changed_step']:
        raise ValueError('pair or contrast labels invalid')
    ta,tb=(TOKEN.findall(r['prompt'].lower()) for r in (a,b))
    if Counter(ta)!=Counter(tb) or a['prompt'].rsplit('. ',1)[-1]!=b['prompt'].rsplit('. ',1)[-1]:
        raise ValueError('question or token multiset changed')
    if DIGIT.findall(a['prompt'])!=DIGIT.findall(b['prompt']) or a['numeric_token_indices']!=b['numeric_token_indices']:
        raise ValueError('physical numeral inventory changed')
    diffs=[i for i,(u,v) in enumerate(zip(a['path'],b['path'],strict=True)) if u!=v]
    if diffs!=[a['changed_step']]:
        raise ValueError('not one target pointer changed')
    for r in (a,b):
        nums=list(map(int,DIGIT.findall(r['prompt'])))
        results=[]
        ancestors={len(r['path'])-1}
        for k,n in reversed(list(enumerate(r['path']))):
            if k in ancestors:
                ancestors.update(i for kind,i in (n['left'],n['right']) if kind=='step')
        if len(ancestors)!=len(r['path']):
            raise ValueError('non-contributing step')
        for n in r['path']:
            x,y=[(nums if kind=='raw' else results)[i] for kind,i in (n['left'],n['right'])]
            results.append(OP[n['op']](x,y))
        if results!=r['trace'] or results[-1]!=r['answer'] or not all(1<=n<=127 for n in results):
            raise ValueError('exact verification failed')
    return True


def audit(seed):
    rows=training_rows(seed)
    return dict(rows=len(rows),families=Counter(r['family'] for r in rows[::2]),
                affected=Counter(f'{len(r["path"])}:{r["changed_step"]}' for r in rows[::2]),
                sha256=sha256(json.dumps(rows,separators=(',',':'),sort_keys=True).encode()).hexdigest())
