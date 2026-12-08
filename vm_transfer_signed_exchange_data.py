"""V15 exchange contrast: same raw digit sequence/positions, different event role.

Both model arms use these same originals. Nothing here accesses a held panel.
"""
from collections import Counter, defaultdict
from random import Random
import re

import vm_transfer_factorized_story_data as prior
from vm_neural_transfer_story_frame_data import TOKEN

_SPLITS = {
    'train': (('Nadia','Pavel','Ember'),('Zara','Ivor','Beck'),('Oona','Miles','Dara'),
              ('Ciel','Rune','Nissa'),('Esme','Cedric','Maren'),('Ansel','Cora','Bryn')),
    'dev': (('Tana','Lexi','Zelia'),('Jovan','Kira','Selby'),('Dael','Hera','Oren')),
}
_ITEMS={'train':('sleeves','fasteners','shims','bobbin cases','catches','copper clips','round seals'),
        'dev':('brackets','push pins','tubing caps','beads','sprockets')}
WORDS={
    'train': (
        '<A{s}> carried <N{n}> {item} over to <A{d}>.',
        '<N{n}> {item} were delivered to <A{d}> by <A{s}>.',
        'From <A{s}> to <A{d}> went <N{n}> {item}.',
        'The bundle that <A{d}> collected from <A{s}> held <N{n}> {item}.',
    ),
    'dev': (
        '<A{s}> supplied <A{d}> with <N{n}> {item}.',
        '<N{n}> {item} were issued by <A{s}> to <A{d}>.',
        'Out of the stock kept by <A{s}> went <N{n}> {item}, all to <A{d}>.',
        'The parcel that <A{s}> prepared for <A{d}> contained <N{n}> {item} and reached its destination.',
    ),
}
FORM=('active','passive','preposition','embedded')
CONTRAST=('first_flip','second_flip','both_flip','neutral_stable')
TAG=re.compile(r'<([AN])([0-4])>')


def _render(people,opening,events,q,item,syntax,order,dev):
    beginnings=(
        'At intake <A0> held <N0> {item}, <A1> held <N1>, and <A2> held <N2>.' if dev else
        'The opening amounts were <N0> {item} for <A0>, <N1> for <A1>, and <N2> for <A2>.'
    )
    passages=[beginnings.format(item=item)]
    prefix=('Before inspection: ','At release: ') if dev else ('At opening check: ','At closing check: ')
    for i in order:
        a,b,_=events[i]
        passages.append(prefix[i]+WORDS['dev' if dev else 'train'][syntax].format(s=a,d=b,n=i+3,item=item))
    all_values=[*opening,*(r[2] for r in events)]
    indices={}; actors=defaultdict(list); offset=0; rendered=[]
    for segment in passages:
        start=0; pieces=[]; local_len=0; marked=[]
        for m in TAG.finditer(segment):
            kind,k=m[1],int(m[2]); chunk=segment[start:m.start()]
            local_len+=len(chunk); pieces.append(chunk)
            val=people[k] if kind=='A' else str(all_values[k])
            marked.append((kind,k,local_len))
            pieces.append(val); local_len+=len(val); start=m.end()
        pieces.append(segment[start:])
        sentence=''.join(pieces)
        locations={m.start():offset+j for j,m in enumerate(TOKEN.finditer(sentence.lower()))}
        nearby=defaultdict(list); nums=[]
        for kind,k,c in marked:
            i=locations[c]
            if kind=='A':
                nearby[k].append(i); actors[k].append(i)
            else:
                nums.append(k)
        for k in nums:
            if k<3:
                src,dst=[],nearby[k]
            else:
                a,b,_=events[k-3]
                src,dst=nearby[a],nearby[b]
            indices[k]=(len(indices),src,dst)
        offset+=len(locations)
        rendered.append(sentence)
    query=(f'What was the final count of {item} in the hands of {people[q]}?' if dev else
           f'How many {item} did {people[q]} have after the closing check?')
    text=' '.join([*rendered,query])
    tokens=TOKEN.findall(text.lower())
    number_positions=[(i,int(t)) for i,t in enumerate(tokens) if t.isdigit()]
    raw_nums=[n for _,n in number_positions]
    assert raw_nums==[all_values[k] for k in sorted(indices,key=lambda k:indices[k][0])]
    counts=dict(enumerate(opening))
    for a,b,n in events:
        assert a!=b and type(n) is int and n>0 and counts[a]>=n
        counts[a]-=n;counts[b]+=n
        assert all(0<=v<=31 for v in counts.values())
    def role(a,b):
        if a==q: return -1
        if b==q: return 1
        return 0
    signs=[role(a,b) for a,b,_ in events]
    plan=[indices[q][0],signs[0],indices[3][0],signs[1],indices[4][0]]
    x,s,i,t,j=plan
    assert raw_nums[x]+s*raw_nums[i]+t*raw_nums[j]==counts[q]
    ordered=sorted(indices.values())
    frames=dict(question=actors[q],source=[x[1] for x in ordered],target=[x[2] for x in ordered])
    assert all(tokens[i]==people[q].lower() for i in frames['question'])
    assert all(i<offset for roles in (frames['source'],frames['target']) for r in roles for i in r)
    return (dict(text=text,plan=plan,answer=counts[q],status='unique',frame_targets=frames),
            query,number_positions,Counter(tokens))


def _rows(seed,parents,split):
    if type(parents) is not int or not 4<=parents<=1024:
        raise ValueError('parents must be an integer in 4..1024')
    dev=split=='dev'
    rng=Random(f'transfer-v15-signed-exchange/{split}/{seed}')
    keep=parents//2
    fixed=(prior.development_rows if dev else prior.training_rows)(seed,keep)
    seen={r['text'] for r in fixed}; extra=[]
    for i in range(parents-keep):
        contrast=i%4; syntax=(i//4)%4; order=(1,0) if ((i//4+i)%2 if dev else (i//16)%2) else (0,1)
        flip_set=((0,),(1,),(0,1),((i//(4 if dev else 32))%2,))[contrast]
        parent=f'exchange-{split}-{seed}-{i:04d}'
        while True:
            people=rng.choice(_SPLITS[split]);item=rng.choice(_ITEMS[split])
            opening=rng.sample(range(10,20),3); q,b,c=rng.sample(range(3),3)
            qty=rng.sample(range(1,7),2)
            events=[]
            for j,n in enumerate(qty):
                x,y=(b,c) if contrast==3 and j not in flip_set else (q,b if j==0 else c)
                if rng.randrange(2): x,y=y,x
                events.append((x,y,n))
            twin=[(y,x,n) if j in flip_set else (x,y,n) for j,(x,y,n) in enumerate(events)]
            left,query,numbers,tokens=_render(people,opening,events,q,item,syntax,order,dev)
            right,qq,nn,tt=_render(people,opening,twin,q,item,syntax,order,dev)
            assert (query,numbers,tokens)==(qq,nn,tt)
            assert left['plan'][::2]==right['plan'][::2]
            for j,(l,r) in enumerate(zip(left['plan'][1::2],right['plan'][1::2])):
                assert (l==-r and l!=0) if j in flip_set else l==r
                if contrast==3 and j not in flip_set:
                    assert l==r==0 and qty[j]>0
            if left['answer']==right['answer'] or left['text'] in seen or right['text'] in seen:
                continue
            for j,row in enumerate((left,right)):
                assert row['text'] not in seen
                seen.add(row['text'])
                extra.append(dict(id=f'{parent}-{j}',parent=parent,family=f'exchange_{CONTRAST[contrast]}_{FORM[syntax]}',**row))
            break
    return [*fixed,*extra]


def training_rows(seed,parents=256):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=32):
    return _rows(seed,parents,'dev')
