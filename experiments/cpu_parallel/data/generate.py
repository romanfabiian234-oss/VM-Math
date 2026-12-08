import argparse, collections, hashlib, itertools, json, random, re
from pathlib import Path

FAMILIES=('event_inventory','purchase','production','geometry')
NAMES=(('Ari','Bo'),('Cleo','Dara'),('Emil','Faye'),('Gia','Hugo'))
BODY=(
 ('{x} had {a} cards and received {b} more. {y} had {c} cards and gave away {d}.',
  'At first {y} owned {c} cards, then gave away {d}. {x} started with {a} cards and got {b} more.',
  '{a} cards belonged to {x} before {b} arrived. {c} cards belonged to {y} before {d} were given away.'),
 ('{x} bought {a} tickets for {b} dollars each. {y} bought {c} tickets for {d} dollars each.',
  '{y} paid {d} dollars per ticket for {c} tickets. {x} paid {b} dollars per ticket for {a} tickets.',
  'One order, from {x}, was for {a} tickets priced at {b} dollars apiece. The {y} order was {c} tickets at {d} dollars apiece.'),
 ('{x} made {a} boxes with {b} items in each, then added {c} loose items.',
  'There were {c} loose items besides the {a} boxes. Each box made by {x} contained {b} items.',
  'Each of the {a} completed boxes contained {b} items. {x} also had {c} unpacked items.'),
 ('A rectangular garden is {a} meters long and {b} meters wide.',
  'The width of a rectangular garden is {b} meters, and its length is {a} meters.',
  'The two side lengths of a rectangular garden are {a} meters and {b} meters.'))
ASK=(
 (('How many cards does {x} now have?','How many cards does {y} now have?'),
  ('What is the final card count for {x}?','What is the final card count for {y}?'),
  ("Find {x}'s current inventory of cards.","Find {y}'s current inventory of cards.")),
 (('How many dollars did {x} spend?','How many dollars did {y} spend?'),
  ("What was {x}'s total bill?","What was {y}'s total bill?"),
  ('Find the cost of the tickets for {x}.','Find the cost of the tickets for {y}.')),
 (('How many items are in the boxes only?','How many items are there including loose items?'),
  ('Find the packed item count.','Find the total item count, packed and unpacked.'),
  ('What is the count inside the boxes?','What is the count across the boxes and loose items together?')),
 (('How many square meters is the area?','How many meters is the perimeter?'),
  ("Find the garden's area in square meters.",'Find the distance around the garden in meters.'),
  ('What is the surface area of this garden?','What is the total length of the boundary of this garden?')))
INDEX=(((0,1,2,3),(2,3,0,1),(0,1,2,3)),((0,1,2,3),(3,2,1,0),(0,1,2,3)),
       ((0,1,2),(2,0,1),(0,1,2)),((0,1),(1,0),(0,1)))

def label(f,a,b,c,d):
    return ((a+b,c-d),(a*b,c*d),(a*b,a*b+c),(a*b,2*(a+b)))[f]

def verify(f,body_form,body,values,answers):
    nums=tuple(map(int,re.findall(r'\d+',body)))
    slots=INDEX[f][body_form]
    if nums!=tuple(values[i] for i in slots):
        raise ValueError("numeric text binding")
    v=dict(zip(slots,nums)); a,b=v[0],v[1]
    if f==0:
        c,d=v[2],v[3]; check=(len(range(a))+len(range(b)),len(range(d,c)))
    elif f==1:
        check=(sum(itertools.repeat(b,a)),sum(itertools.repeat(v[3],v[2])))
    elif f==2:
        total=sum(itertools.repeat(b,a)); check=(total,sum((total,v[2])))
    else:
        check=(sum(itertools.repeat(a,b)),sum((a,b,a,b)))
    if check!=answers or min(check)<=0 or check[0]==check[1]:
        raise ValueError("wrong or degenerate pair")

def generate(seed, per_structure, out=None):
    rng=random.Random(seed); fingerprints={}; scene_keys=set()
    normalize=re.compile(r'\d+|\b(?:'+'|'.join(z for p in NAMES for z in p)+r')\b')
    stats={'train':collections.Counter(),'held':collections.Counter()}
    dig={s:hashlib.sha256() for s in stats}
    streams={s:(None if out is None else (out/(s+'.jsonl.tmp')).open('w')) for s in stats}
    try:
        for f,family in enumerate(FAMILIES):
            for i,j in itertools.product(range(3),repeat=2):
                structural=(family,i,j)
                split='held' if (i+j)%3==2 else 'train'
                seen=set(); emitted=0; left_first=0
                while emitted<per_structure:
                    n=tuple(rng.randint(2,140) for _ in range(4))
                    if f==0 and n[2]<=n[3]: continue
                    values=label(f,*n)
                    if values[0]==values[1]: continue
                    x,y=NAMES[rng.randrange(len(NAMES))]
                    row=dict(zip(('a','b','c','d'),n)); row.update(x=x,y=y)
                    body=BODY[f][i].format(**row)
                    scene=(f,tuple(sorted(n[:2])) if f==3 else n[:3] if f==2 else n)
                    if body in seen or scene in scene_keys: continue
                    seen.add(body); scene_keys.add(scene)
                    q=tuple(z.format(**row) for z in ASK[f][j])
                    if q[0]==q[1]: raise ValueError('identical semantic pair')
                    verify(f,i,body,n,values)
                    order=(0,1) if emitted%2==0 else (1,0)
                    p=[{'question':body+' '+q[k],'answer':'#### '+str(values[k])} for k in order]
                    shape=tuple(sorted(normalize.sub('_',r['question']) for r in p))
                    previous=fingerprints.setdefault(shape,(split,structural))
                    if previous!=(split,structural): raise ValueError(f'template collision {structural} {previous}')
                    wire=json.dumps({'family':family,'body_style':i,'question_style':j,'queries':p},separators=(',',':'))+'\n'
                    dig[split].update(wire.encode())
                    if streams[split] is not None: streams[split].write(wire)
                    stats[split][family]+=1
                    emitted+=1; left_first+=int(order[0]==0)
                if abs(2*left_first-emitted)>1: raise ValueError('answer orientation imbalance')
    finally:
        for stream in streams.values():
            if stream is not None: stream.close()
    if out is not None:
        for s in stats: (out/(s+'.jsonl.tmp')).replace(out/(s+'.jsonl'))
    return dict(seed=seed,per_structure=per_structure,
                pairs={s:dict(v) for s,v in stats.items()},
                rows={s:2*sum(v.values()) for s,v in stats.items()},
                structures={s:sum(k[0]==s for k in fingerprints.values()) for s in stats},
                sha256={s:v.hexdigest() for s,v in dig.items()},arithmetic_verified=True,
                scene_overlap_note='pair skeletons and canonical numeric scenes disjoint; individual phrasing styles intentionally shared')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('directory',type=Path,nargs='?')
    p.add_argument('--per-structure',type=int,default=400)
    a=p.parse_args()
    if not 1<=a.per_structure<=800: p.error('bounded allocation')
    if a.directory is not None: a.directory.mkdir(parents=True,exist_ok=True)
    summary=generate(70301,a.per_structure,a.directory)
    data=json.dumps(summary,sort_keys=True)+'\n'
    if a.directory is not None:
        tmp=a.directory/'summary.json.tmp'; tmp.write_text(data); tmp.replace(a.directory/'summary.json')
    print(data,end='')
