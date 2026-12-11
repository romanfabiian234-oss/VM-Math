"""Train source-separated lexical and graph proof-support rankers on FOLIO."""
import argparse
from collections import Counter
from functools import lru_cache
import json
import math
from pathlib import Path
import numpy as np
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import TRAIN, VALID, LICENSE, content, facts
from research_folio_exact_monadic_v563 import parse, independent, polarity
from research_folio_proof_support_v676 import words


def admitted(path,blocked=()):
    seen=set()
    for line in path.read_text().splitlines():
        r=json.loads(line)
        root=facts(r)
        q=r['conclusion']
        key=(root,q)
        if 'conclusion-FOL' not in r or root in blocked or key in seen or len(r['premises'])!=len(r['premises-FOL']) or len(r['premises'])>9 or r['label'] not in ('True','False'):
            continue
        seen.add(key)
        try:
            f=tuple(parse(x) for x in r['premises-FOL']);h=parse(r['conclusion-FOL'])
        except ValueError:
            continue
        n=len(f); full=(1<<n)-1
        t=polarity(h,r['label']=='True');b=polarity(h,r['label']=='False')
        @lru_cache(maxsize=None)
        def check(m):
            fs=tuple(z for i,z in enumerate(f) if m&(1<<i))
            return independent(fs+(t,))
        if check(full) is not False or independent(f+(b,)) is not True:
            continue
        deleted=[check(full^(1<<i)) for i in range(n)]
        if any(v is None for v in deleted):
            continue
        greedy=full
        for i in range(n):
            if check(greedy^(1<<i)) is False:
                greedy^=1<<i
        yield root,r['premises'],q,np.array(deleted,dtype=int),greedy.bit_count(),check


def matrix(sentences,query,idf):
    ps=[words(s) for s in sentences];q=words(query);n=len(ps)
    wt=lambda s:sum(idf.get(v,1.0) for v in s)
    shared=np.array([wt(p&q) for p in ps])
    query_edge=np.array([wt(p&q)/max(1,wt(p|q)) for p in ps])
    edges=np.array([[wt(a&b)/max(1,wt(a|b)) if i!=j else 0
                     for j,b in enumerate(ps)] for i,a in enumerate(ps)])
    row=edges.sum(axis=1)
    fwd=edges@query_edge/np.maximum(1,row)
    two=edges@fwd/np.maximum(1,row)
    x=np.stack([np.ones(n),np.arange(n)/max(1,n-1),[len(s) for s in ps],
                [len(p&q) for p in ps],shared,query_edge,
                [sum(v in s.casefold().split() for v in ('if','all','every','no','not','none')) for s in sentences]],1)
    return x,np.column_stack((x,row,fwd,two))


def fit(x,y):
    mu=x.mean(0); s=np.maximum(x.std(0),1e-4);mu[0]=0;s[0]=1
    x=(x-mu)/s
    w=np.zeros(x.shape[1])
    trade=np.where(y==1,len(y)/(2*sum(y==1)),len(y)/(2*sum(y==0)))
    penalty=np.ones(len(w));penalty[0]=0
    for _ in range(360):
        p=1/(1+np.exp(-np.clip(x@w,-20,20)))
        w-=0.5*(x.T@((p-y)*trade)/len(y)+0.04*w*penalty)
    return lambda X: ((X-mu)/s)@w


import random


def forward(rows,held=-1):
    active=0
    changes=True
    while changes:
        old=active
        for i,(premise,conclusion,_) in enumerate(rows):
            if i!=held and premise&active==premise:
                active|=conclusion
        changes=old!=active
    return active


def independent_truth(rows,goal,held=-1):
    for m in range(1<<9):
        if m&goal==goal:
            continue
        if all(i==held or m&p!=p or m&c for i,(p,c,_) in enumerate(rows)):
            return False
    return True


def world(r,held=False):
    # Disjoint token pools and rule wordings across generated train and test.
    names=r.sample(('ash umber amber teal ivory lilac indigo mint mauve olive cobalt slate scarlet peach rust azure coral sage' if not held else
                    'maple cedar fir cypress magnolia willow birch dogwood elm spruce juniper oak poplar palm yew acacia teak pear').split(),9)
    actor=r.choice(('Ada','Bert','Cedric','Dara') if not held else ('Mina','Nico','Olga','Paulo'))
    form=r.randrange(4)
    rules=[((),0),((),1),((0,),2),((2,1),3),((3,),4)]
    if form==0:rules.append(((1,),2))
    if form==1:rules=[((),0),((),1),((0,),2),((1,),3),((2,3),4)]
    if form==2:rules=[((),0),((0,),2),((2,),3),((3,),4),((4,),6)]
    if form==3:rules=[((),0),((),1),((0,1),2),((2,),4),((0,),3)]
    # Goal-name overlap is deliberately distractive in outgoing rules.
    rules += [((4,),5),((7,),4),((2,),6),((),8)]
    if r.random()<0.45:rules.append(((6,),7))
    rows=[]
    for before,after in rules:
        goal=names[after]
        if not before:
            text=(f'{actor} is marked {goal}.' if not held else f'The {goal} label is present on {actor}.')
        else:
            body=' and '.join(names[i] for i in before)
            if held:
                text=r.choice((f'The label {goal} follows from {body}.',
                               f'Any item marked {body} acquires the {goal} label.'))
            else:
                text=r.choice((f'If an object has {body} it has {goal}.',
                               f'Objects with {body} must be {goal}.'))
        rows.append((sum(1<<i for i in before),1<<after,text))
    r.shuffle(rows)
    q=f'Does {actor} have label {names[4]}?'
    return rows,q,1<<4


def safe_dataset(r,n,held=False):
    examples=[];agree=0
    for i in range(n):
        rows,q,g=world(r,held)
        assert forward(rows)&g
        y=np.array([int(not forward(rows,k)&g) for k in range(len(rows))])
        if i<32:
            assert independent_truth(rows,g)
            for k,essential in enumerate(y):
                assert independent_truth(rows,g,k)==(not essential)
                agree+=1
        examples.append((rows,q,g,y))
    assert examples and sum(int(sum(y)) for _,_,_,y in examples)>0
    return examples,agree


def score(c,group,x,z,y,k,lex,graph,oracle):
    opts=dict(prefix=-np.arange(len(y)), overlap=x[:,3], lexical=lex(x), graph=graph(z))
    c[group+'_worlds']+=1;c[group+'_del_pairs']+=len(y)
    for model,s in opts.items():
        ix=sorted(range(len(s)),key=lambda i:(-s[i],i))[:k]
        c[group+'_'+model+'_same_k']+=oracle(ix)
    for model,s in (('lexical',opts['lexical']),('graph',opts['graph']),('all_needed',np.ones(len(y)))):
        for u,v in zip((s>0).astype(int),y):
            c[group+'_'+model+f'_del_pred{u}_true{v}']+=1


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    content(a.source/'validation.jsonl',VALID);content(a.source/'LICENSE',LICENSE)
    train,ta=safe_dataset(random.Random(680),900)
    test,va=safe_dataset(random.Random(681),220,True)
    df=Counter()
    for rows,q,g,y in train:
        df.update(set.union(set(),*(words(w) for _,_,w in rows)))
    idf={w:1+math.log((len(train)+1)/(1+n)) for w,n in df.items()}
    mx=[matrix([w for _,_,w in r],q,idf) for r,q,g,y in train];y=np.concatenate([v for _,_,_,v in train])
    assert len(set(y))==2
    lex=fit(np.concatenate([x[0] for x in mx]),y)
    graph=fit(np.concatenate([x[1] for x in mx]),y)
    c=Counter()
    for rows,q,g,y in test:
        def oracle(idx):
            return bool(forward([rows[i] for i in idx])&g)
        # Use a certified sufficient size, derived without text features.
        idx=list(range(len(rows)))
        for i in list(idx):
            candidate=[j for j in idx if i!=j]
            if oracle(candidate):
                idx=candidate
        x,z=matrix([w for _,_,w in rows],q,idf)
        score(c,'generated',x,z,y,len(idx),lex,graph,oracle)
    heldroots=set()
    for root,s,q,y,k,check in admitted(a.source/'validation.jsonl'):
        x,z=matrix(s,q,idf)
        def oracle(idx):
            return check(sum(1<<i for i in idx)) is False
        score(c,'folio',x,z,y,k,lex,graph,oracle)
        heldroots.add(root)
    atomic(a.out,dict(route='certified_horn_support_ranker_transfer',train_worlds=len(train),fit_count=2,
        independently_checked_deletions=ta+va,folio_story_roots=len(heldroots),counts=dict(c)))
if __name__=='__main__':main()
