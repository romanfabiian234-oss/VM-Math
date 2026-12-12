"""A constrained, text-only observation chart; physical numbers and names
are never intrinsic label features. Assumes exactly 3 distinct named
actors, 3 sentences with 1 number each, and a single non-numeric goal.
Every statement mentions one owner or owner and reference/witness.
No deployment changes; unsupported texts fail rather than silently infer.
"""
from pathlib import Path
from hashlib import sha256
from itertools import product
from functools import lru_cache
from collections import Counter,defaultdict
import json,re,argparse
import d12xar_forest_data as G
F=G.F
SIGNS=(0,1,-1)
CHOICE=tuple(product(range(2),SIGNS))
def parse(text):
    # A narrow deterministic frontend for template experiments; this
    # marks capitalized entities, not arbitrarily named people in prose.
    if not isinstance(text,str)or len(text)>1500:raise ValueError('input')
    if re.search(r'[^a-zA-Z0-9 ,;.\t\n?]',text):raise ValueError('surface')
    sentences=[s.strip()for s in re.split(r'[.?]',text)if s.strip()]
    if len(sentences)!=4:raise ValueError('segments')
    vals=[];entities=[];mentions=[];tokens=[];goals=[]
    for s in sentences:
        if re.search(r'[a-zA-Z]\d|\d[a-zA-Z]',s):raise ValueError('boundary')
        words=re.findall('[a-zA-Z]+|[0-9]+|[,;]',s)
        numbers=[w for w in words if w.isdigit()]
        if not numbers:
            goals.append(tuple(w.lower()for w in words));continue
        if len(numbers)!=1 or len(numbers[0])>7 or numbers[0][0]=='0':raise ValueError('numeric')
        vals.append(int(numbers[0]));t=[];m=[]
        for i,w in enumerate(words):
            if w.isdigit():t.append('#')
            elif w.istitle()and not(i==0 and w.lower() in ('in','as','the','for','according','compared','with','taking','using','relative')):
                t.append('@')
                if w not in entities:entities.append(w)
                m.append(entities.index(w))
            else:t.append(w.lower())
        if len(m)not in (1,2)or len(m)!=len(set(m)):raise ValueError('mentions')
        mentions.append(tuple(m));tokens.append(tuple(t))
    if len(vals)!=3 or len(goals)!=1 or len(entities)!=3:raise ValueError('scope')
    if not set(goals[0])&{'total','average','mean','sum'}:raise ValueError('target')
    return tuple(tokens),goals[0],tuple(mentions),tuple(vals),tuple(entities)

@lru_cache(None)
def chart(mentions):
    # The raw mention positions are all we know: any named second entity
    # may be evidence of a relation OR an incidental observer.
    out=[]
    for picks in product(*[(0,)if len(a)==1 else range(6)for a in mentions]):
        choice=[CHOICE[i]for i in picks]
        owners=[mentions[i][d]for i,(d,s)in enumerate(choice)]
        if len(set(owners))<3:continue
        forest=tuple((i,1)if s==0 else (owners.index(mentions[i][1-d]),s)
                    for i,(d,s)in enumerate(choice))
        if not all(F.ancestors(forest,i)for i in range(3)):continue
        out.append((picks,forest,F.weights(forest)))
    return tuple(out)

def features(t,style='pos'):
    # slot, object and goal are separated by deterministic surface tokens.
    f=Counter(('uni',w)for w in t)
    if style=='bag':return f
    z=('^',)+t+('$',)
    f.update(('bi',a,b)for a,b in zip(z,z[1:]))
    f.update(('tri',a,b,c)for a,b,c in zip(z,z[1:],z[2:]))
    for index,w in enumerate(t):
        f['start',min(index,4),w]+=1
        f['end',min(len(t)-index-1,4),w]+=1
        if '#'in t:f['offset',max(-4,min(4,index-t.index('#'))),w]+=1
    return f

def audit():
    tr,dev=G.split();counts=Counter();size=Counter();pairs=Counter();classes=Counter()
    for name,rows in [('train',tr)]+list(dev.items()):
        for r in rows:
            tokens,goal,m,x,actors=parse(r['text']);assert x==r['numbers']
            choices=chart(m)
            assert choices
            target=tuple(CHOICE.index(q)for q in r['roles'])
            hit=[t for t in choices if t[0]==target]
            assert len(hit)==1 and hit[0][1:]==(r['forest'],r['coeff'])
            assert tuple(actors[m[i][CHOICE[j][0]]]for i,j in enumerate(target))==r['owners']
            size[len(choices)]+=1
            classes[len(set(o[2]for o in choices))]+=1
            counts[name]+=1
            new=re.sub(r'\d+',lambda m:str(int(m[0])+101),r['text'])
            assert parse(new)[:3]==(tokens,goal,m)
            names=dict(zip(r['owners'],('Alexis','Cory','Pia')))
            new=re.sub(r'\b\w+\b',lambda m:names.get(m[0],m[0]),r['text'])
            assert parse(new)[:4]==(tokens,goal,m,x)
        if name!='train':
            for i in range(0,len(rows),4):
                a,b,c,d=[parse(r['text'])for r in rows[i:i+4]]
                assert a[:2]==c[:2]and b[:2]==d[:2]
                assert a[2]!=c[2]and b[2]!=d[2]
                pairs[name]+=int(Counter(a[1])==Counter(b[1]))
    return dict(route='forest_inference_chart',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
       counts=counts,legal_paths=size,unique_functions=classes,bag_goal_twins_word_tokenized=pairs,
       raw_relabels=sum(counts.values()),numeric_invariance=sum(counts.values()),
       caveat='Supersedes punctuation-attached whitespace bag count in forest-data. No weights or natural prompt claims. Structural probes validate surface chart coverage, not language accuracy.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();d=audit()
    with a.out.open('x')as f:json.dump(d,f,indent=2,sort_keys=True)
