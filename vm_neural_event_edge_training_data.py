"""Original event→quantity TRAIN and development prompts, never held fixtures.

Schema: story/query, all sentence event spans and decimal quantity spans
(start inclusive, end exclusive, Python characters), plus training-only
gold_edge [event_id, quantity_id] or null and query-independent positive
links. Each link cites exact actor/time spans where they exist. Event and
quantity candidates carry no truth, relation, overlap or validity flag.

Labels reflect construction of the original prose, not numeric answer
agreement. Same-value siblings must still link to distinct evidence.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import re


TRAIN_NAMES=("Ada","Brett","Cleo","Dorian","Ellis","Freya","Gwen","Hugo","Inez","Joan","Kiran",
             "Luca","Mina","Noor","Otis","Pia","Ravi","Selma","Tariq","Una","Vera","Wes","Yael","Zora")
DEV_NAMES=("Amari","Belen","Cyrus","Dina","Emil","Faye","Grant","Hazel","Ivo","Juno",
           "Kelda","Lior","Mei","Nico","Oona","Pavel","Rhea","Suki","Tobin","Vanya")
TRAIN_ITEMS=("badges","crates","posters","booklets","ribbons","folders","tags","sleeves","boards","cards")
DEV_ITEMS=("lanterns","notebooks","frames","signs","envelopes","tickets","panels","labels")
TIMES=("Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday")
ACTIONS=(("sealed","seal","sealing"),("labeled","label","labeling"),
         ("counted","count","counting"),("packed","pack","packing"),
         ("sorted","sort","sorting"),("checked","check","checking"),
         ("printed","print","printing"),("delivered","deliver","delivery"))
FAMILIES=("actor_parallel","time_swaps","planned_actual","cross_sentence","actor_action","equipment_decoy")
NUM=re.compile(r"(?<![\w])[0-9]+(?![\w])",re.ASCII)
SENT=re.compile(r"[^.!?]+[.!?]",re.ASCII)


def _span(text,word,offset):
    loc=text.index(word)
    if text.count(word)!=1:
        raise ValueError("nonunique template span")
    return [offset+loc,offset+loc+len(word)]


def _question(actor,time,act,role,item,style):
    verb=act[1]
    when="" if time is None else f" on {time}"
    if role=="planned":
        opts=(f"How many {item} did {actor} plan to {verb}{when}?",
              f"What number of {item} was {actor} aiming to {verb}{when}?")
    else:
        opts=(f"How many {item} did {actor} {verb}{when}?",
              f"What was {actor}'s actual count of {item} for {act[2]}{when}?")
    return opts[style%2]


def _story(seed,index,split):
    token=sha256(f"vm-event-edge-original-v1:{split}:{seed}:{index}".encode()).digest()
    rng=random.Random(int.from_bytes(token[:16],"little"))
    actors=rng.sample(TRAIN_NAMES if split=="train" else DEV_NAMES,4)
    times=rng.sample(TIMES,4)
    acts=rng.sample(ACTIONS,3)
    item=rng.choice(TRAIN_ITEMS if split=="train" else DEV_ITEMS)
    family=FAMILIES[index%len(FAMILIES)]
    amount=rng.randrange(4,43)
    same=index%4!=0
    other=amount if same else amount+rng.choice((-2,-1,1,2,3))
    d1,d2=rng.randrange(5,40),rng.randrange(5,40)
    # A block contains one or more adjacent sentences and numeric referents.
    # Linked quantities need not occur in the event sentence (source anaphora).
    blocks=[]

    def direct(key,n):
        actor,time,act,role=key
        forms=(f"On {time}, {actor} {act[0]} {n} {item}.",
               f"{actor} {act[0]} {n} {item} on {time}.",
               f"The {time} log says {actor} {act[0]} {n} {item}.")
        sentence=forms[(rng.randrange(len(forms))+(split=="dev"))%len(forms)]
        blocks.append(([sentence],[(key,0,0,0,actor,time)]))

    def planned(actor,time,act,n_plan,n_actual):
        plan=(actor,time,act,"planned"); actual=(actor,time,act,"actual")
        if index%2:
            line=f"On {time}, {actor} {act[0]} {n_actual} {item} after planning to {act[1]} {n_plan}."
            targets=[(actual,0,0,0,actor,time),(plan,0,0,1,actor,time)]
        else:
            line=f"On {time}, {actor} planned to {act[1]} {n_plan} {item} but actually {act[0]} {n_actual}."
            targets=[(plan,0,0,0,actor,time),(actual,0,0,1,actor,time)]
        blocks.append(([line],targets))
        return plan,actual

    def cross(key,n):
        actor,time,act,role=key
        if (index+(split=="dev"))%2:
            lines=[f"On {time}, {actor} finished the {act[2]} run for the {item}.",
                   f"The tally for that run was {n} {item}."]
        else:
            lines=[f"{actor}'s {act[2]} run for the {item} took place on {time}.",
                   f"Its log gave a final count of {n} {item}."]
        blocks.append((lines,[(key,0,1,0,actor,time)]))

    def add_notice():
        line=f"A supply note listed {d1} empty trays and {d2} spare hooks."
        blocks.append(([line],[(None,0,0,0,None,None),(None,0,0,1,None,None)]))

    def fact(a,t,g,role="actual"):
        return actors[a],times[t],acts[g],role

    if family=="actor_parallel":
        a,b=fact(0,0,0),fact(1,0,0);direct(a,amount);direct(b,other)
        direct(fact(0,0,1),d1);direct(fact(1,1,0),d2)
    elif family=="time_swaps":
        a,b=fact(0,0,0),fact(0,1,0);direct(a,amount);direct(b,other)
        direct(fact(1,0,0),d1);direct(fact(0,1,1),d2)
    elif family=="planned_actual":
        a,b=planned(actors[0],times[0],acts[0],amount,other)
        direct(fact(1,0,0),d1);add_notice()
    elif family=="cross_sentence":
        a,b=fact(0,0,0),fact(1,1,0);cross(a,amount);cross(b,other)
        direct(fact(1,0,1),d1);add_notice()
    elif family=="actor_action":
        a,b=fact(0,0,0),fact(0,0,1);direct(a,amount);direct(b,other)
        direct(fact(1,0,0),d1);direct(fact(0,1,0),d2)
    else:
        a,b=fact(0,0,0),fact(1,1,1);direct(a,amount);direct(b,other)
        planned(actors[0],times[2],acts[1],d1,d2);add_notice()

    rng.shuffle(blocks)
    chunks=[];edges=[];gold={}
    offset=0;sent_id=0;qty_id=0
    for lines,declared in blocks:
        emitted=[]
        for line in lines:
            raw_matches=list(NUM.finditer(line))
            event=f"e{sent_id}"; sent_id+=1
            emitted.append((line,event,offset,
                            [(f"q{qty_id+j}",m) for j,m in enumerate(raw_matches)]))
            qty_id+=len(raw_matches)
            chunks.append(line)
            offset+=len(line)+1
        for key,si,qi,order,actor,time in declared:
            line,eid,start,_=emitted[si]
            qid,_=emitted[qi][3][order]
            link=dict(event_id=eid,quantity_id=qid,
                      actor_span=None if actor is None else _span(line,actor,start),
                      time_span=None if time is None else _span(line,time,start))
            edges.append(link)
            if key is not None:
                if key in gold:raise ValueError("nonunique supported semantic key")
                gold[key]=[eid,qid]
    story=" ".join(chunks)
    events=[dict(id=f"e{i}",start=m.start()+len(m.group())-len(m.group().lstrip()),end=m.end())
            for i,m in enumerate(SENT.finditer(story))]
    quantities=[dict(id=f"q{i}",start=m.start(),end=m.end()) for i,m in enumerate(NUM.finditer(story))]
    if len(events)!=sent_id or len(quantities)!=qty_id or len(edges)!=len(quantities):
        raise ValueError("query-blind candidate extraction lost an authored span")
    if {r["quantity_id"] for r in edges}!={z["id"] for z in quantities}:
        raise ValueError("authored evidence links must cover numeric occurrences")
    base=dict(pair=f"{split}-{seed}-{index:03}",family=family,story=story,events=events,
              quantities=quantities,links=edges)
    output=[]
    a,b=(a,b) if rng.random()<.5 else (b,a)
    for j,key in enumerate((a,b)):
        query=_question(*key,item,style=(index+j+(split=="dev"))%2)
        output.append(dict(base,id=f"{base['pair']}-{j}",query=query,gold_edge=gold[key]))
    # Unsupported variants come from an absent actor/time or a wrong
    # conjunction of known dimensions. Ambiguity has two actual matches.
    ambiguous=[key for key in gold if key[3]=="actual" and sum(
        other_key[0]==key[0] and other_key[2:]==key[2:] for other_key in gold)>1]
    mode=(index//len(FAMILIES)+index)%4
    unbound=[key for key in product(*(sorted({x[k] for x in gold}) for k in range(4))) if key not in gold]
    if mode==0 and ambiguous:
        actor,_,act,role=rng.choice(ambiguous)
        key=(actor,None,act,role)
        reason="ambiguous_time"
    elif mode==1:
        key=fact(3,0,0)
        reason="absent_actor"
    elif mode==2 and unbound:
        key=rng.choice(unbound)
        reason="wrong_binding"
    else:
        key=fact(0,3,0)
        reason="absent_time"
    if key in gold:raise ValueError("negative template has a supported edge")
    query=_question(*key,item,style=index%2)
    output.append(dict(base,id=f"{base['pair']}-null",query=query,gold_edge=None,null_reason=reason))
    return output


def _rows(seed,parents,split):
    if type(seed) is not int or not 0<=seed<2**31 or type(parents) is not int or not 1<=parents<=150:
        raise ValueError("bounded original event generator")
    out=[row for i in range(parents) for row in _story(seed,i,split)]
    ids={r["id"] for r in out}
    if len(ids)!=len(out):
        raise ValueError("duplicate generated identities")
    return out


def training_rows(seed=37,parents=128):
    return _rows(seed,parents,"train")


def development_rows(seed=37,parents=24):
    """Original dev parents have disjoint name/item inventories; not external holdout."""
    return _rows(seed,parents,"dev")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--parents",type=int,default=128)
    p.add_argument("--split",choices=("train","dev"),default="train")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    rows=_rows(a.seed,a.parents,a.split)
    z=dict(schema="vm-neural-event-edge-original-v1",split=a.split,seed=a.seed,parents=a.parents,rows=rows)
    raw=(json.dumps(z,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n").encode()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_bytes(raw);tmp.replace(a.out)
    print(json.dumps(dict(rows=len(rows),parents=a.parents,sha256=sha256(raw).hexdigest(),
                          families=dict(Counter(r["family"] for r in rows))),sort_keys=True))


if __name__=="__main__":
    main()
