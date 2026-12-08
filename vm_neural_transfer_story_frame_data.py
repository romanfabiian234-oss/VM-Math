"""Original frame-supervision train/dev source; never reads any held material."""
from collections import defaultdict
from itertools import product
from random import Random
import re

TOKEN = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?|[0-9]+|[^\w\s]", re.UNICODE)
NAMES = {
    'train': (('Faye','Cato','Jem'),('Dale','Ona','Reed'),('Lark','Nell','Penn'),
              ('Arlo','Eve','Seth'),('Gwen','Hart','Isa'),('Nia','Drew','Sol')),
    'dev': (('Alden','Bess','Hollis'),('Darcy','Greer','Noor'),('Pearl','Vera','Zeke')),
}
ITEM = {
    'train': ('felts','rods','blanks','cords','washers','patches'),
    'dev': ('grommets','tassels','dowels','studs'),
}
FAMILY = ('focus_switch','direction_flip','chronology','same_amount_decoy',
          'irrelevant_event','missing_direction','missing_opening','counterfactual_receiver')


def _render(names,item,opening,events,order,query,style,dev):
    spans = {}
    pieces = []
    # Private placeholders mark roles before rendering. M denotes a numeric event.
    for actor,n in enumerate(opening):
        name=f'<A{actor}>'
        if n is None:
            pieces.append((f'No opening count survives for {name}.' if dev else
                           f'{name} had not logged an opening count.'))
        elif dev:
            pieces.append(f'At intake, the balance assigned to {name} was <M{actor}> {item}.')
        elif style%2:
            pieces.append(f'{name} began with <M{actor}> {item}.')
        else:
            pieces.append(f'The opening entry shows <M{actor}> {item} for {name}.')
    for ix in order:
        src,dst,n,known = events[ix]
        left=f'<A{src}>'
        right=f'<A{dst}>'
        mag=f'<M{len(names)+ix}>'
        time = (('At inspection','At dispatch','On the following day') if dev else
                ('After opening','Before close','The following morning' ))[ix]
        if not known:
            line=f'{time}, the slip records {mag} {item} between {left} and {right}, with no indication of which way they went.'
        elif dev and style%2:
            line=f'{time}, a parcel of {mag} {item} went from {left} into the stock held by {right}.'
        elif dev:
            line=f'{right} received {mag} {item} out of the balance held by {left}, {time.lower()}.'
        elif style%3==0:
            line=f'{time}, {left} handed {mag} {item} to {right}.'
        elif style%3==1:
            line=f'{time}, {right} took delivery of {mag} {item} from {left}.'
        else:
            line=f'A batch of {mag} {item} left {left} for {right}, {time.lower()}.'
        pieces.append(line)
    actor_indices=defaultdict(list)
    numeric={}
    narr=[]
    token_offset=0
    tag=re.compile(r'<([AM])([0-9]+)>')
    for line in pieces:
        clause=[]
        marked=[]
        start=0
        for m in tag.finditer(line):
            clause.append(line[start:m.start()])
            kind,ix=m.group(1),int(m.group(2))
            val=names[ix] if kind=='A' else str(opening[ix] if ix<len(names) else events[ix-len(names)][2])
            marked.append((kind,ix,sum(map(len,clause))))
            clause.append(val)
            start=m.end()
        clause.append(line[start:])
        text=''.join(clause)
        tokens=list(TOKEN.finditer(text.lower()))
        loc={m.start(): token_offset+j for j,m in enumerate(tokens)}
        local_actors=defaultdict(list)
        local_numbers=[]
        for kind,ix,p in marked:
            idx=loc[p]
            if kind=='A':
                actor_indices[ix].append(idx)
                local_actors[ix].append(idx)
            else:
                local_numbers.append(ix)
        for ix in local_numbers:
            if ix<len(names):
                numeric[ix]=(len(numeric),[],local_actors[ix])
            else:
                src,dst,_,known=events[ix-len(names)]
                numeric[ix]=(len(numeric),local_actors[src] if known else [],local_actors[dst] if known else [])
        token_offset +=len(tokens)
        narr.append(text)
    question=(f'How many {item} was {names[query]} holding at dispatch?' if dev else
              f'How many {item} did {names[query]} have after the closing transfer?')
    text=' '.join(narr+[question])
    words=TOKEN.findall(text.lower())
    assert token_offset==len(TOKEN.findall(' '.join(narr).lower()))
    nums=[int(m.group()) for m in re.finditer(r'[0-9]+',text)]
    assert len(nums)==len(numeric)
    sf=[None]*len(nums); tf=[None]*len(nums)
    for ni,s,t in numeric.values():
        sf[ni],tf[ni]=s,t
    frame={'question':actor_indices[query], 'source':sf, 'target':tf}
    assert all(words[k]==names[query].lower() for k in frame['question'])
    assert all(0<=k<token_offset for entries in (sf,tf) for es in entries for k in es)
    return text,frame,nums,numeric


def _possible(opening,events,query):
    missing=[i for i,v in enumerate(opening) if v is None]
    uncertain=[i for i,event in enumerate(events) if not event[3]]
    result=set()
    for ov in product(range(32),repeat=len(missing)):
        for rv in product((False,True),repeat=len(uncertain)):
            bal=list(opening)
            for i,v in zip(missing,ov):
                bal[i]=v
            for i,(a,b,n,_) in enumerate(events):
                if i in uncertain and rv[uncertain.index(i)]:
                    a,b=b,a
                bal[a]-=n
                bal[b]+=n
                if min(bal)<0 or max(bal)>31:
                    break
            else:
                result.add(bal[query])
    return result


def _rows(seed,parents,split):
    if type(parents) is not int or not 1<=parents<=4096:
        raise ValueError('parents must be 1..4096')
    rng=Random(f'transfer-frames/v1/{split}/{seed}')
    dev=split=='dev'
    seen=set(); out=[]
    for i in range(parents):
        family=FAMILY[i%len(FAMILY)]
        while True:
            # Three participants when a genuine distractor/third-party target is present.
            count=3 if family in ('same_amount_decoy','irrelevant_event','counterfactual_receiver') else 2
            names=list(rng.choice(NAMES[split]))
            rng.shuffle(names)
            names=names[:count]
            item=rng.choice(ITEM[split])
            opening=rng.sample(range(10,20),count)
            a,b=rng.sample(range(2),2)
            n,m=rng.sample(range(1,6),2)
            events=[(a,b,n,True),(b,a,m,True)]
            order=[1,0] if family=='chronology' or rng.randrange(4)==0 else [0,1]
            if count==3:
                if family=='irrelevant_event':
                    events[0]=(2,b,n,True)  # actor a is unaffected by the scoped event
                if family in ('same_amount_decoy','irrelevant_event'):
                    # A real later transfer does not change the closing checkpoint.
                    # Print it between opening and the two queried events.
                    events.append((2,b,n if family=='same_amount_decoy' else rng.randint(1,4),True))
                    order.insert(rng.randrange(len(order)+1),2)
            cases=[(opening,events,a),(opening,events,b)]
            if family=='direction_flip':
                cases[1]=(opening,[(b,a,n,True),events[1]],a)
            elif family=='counterfactual_receiver':
                cases[1]=(opening,[(a,2,n,True),events[1]],a)
                cases[0]=(opening,events,b)
                cases[1]=(cases[1][0],cases[1][1],b)
            elif family=='irrelevant_event':
                cases[1]=(opening,events,a)
                cases[0]=(opening,events,b)
            elif family=='missing_direction':
                cases[1]=(opening,[(a,b,n,False),events[1]],a)
            elif family=='missing_opening':
                new=list(opening); new[a]=None
                cases[1]=(new,events,a)
            style=rng.randrange(6)
            parent=f'frames-{split}-{seed}-{i:04d}'
            pair=[]
            for j,(op,ev,q) in enumerate(cases):
                text,frame,nums,numeric=_render(names,item,op,ev,order,q,style,dev)
                possible=_possible(op,ev[:2],q)
                if not possible or text in seen:
                    break
                plan=None; answer=None
                if len(possible)==1:
                    assert op[q] is not None and all(e[3] for e in ev)
                    assert len(ev) in (2,3)
                    ops=[(int(dst==q)-int(src==q),numeric[count+k][0]) for k,(src,dst,_,_) in enumerate(ev[:2])]
                    plan=[numeric[q][0],*ops[0],*ops[1]]
                    ia,s,ix,t,iy=plan
                    answer=next(iter(possible))
                    assert nums[ia]+s*nums[ix]+t*nums[iy]==answer
                pair.append({'id':f'{parent}-{j}','parent':parent,'family':family,
                             'text':text,'plan':plan,'answer':answer,
                             'status':'unique' if plan is not None else 'unknown','frame_targets':frame})
            if len(pair)==2 and pair[0]['text']!=pair[1]['text'] and pair[0]['answer']!=pair[1]['answer']:
                seen.update(r['text'] for r in pair)
                out.extend(pair)
                break
    return out


def training_rows(seed,parents=256):
    return _rows(seed,parents,'train')


def development_rows(seed,parents=32):
    return _rows(seed,parents,'dev')
