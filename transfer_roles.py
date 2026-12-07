"""From-scratch direction probe for multi-event numerical transfer problems."""
from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import time

import numpy as np
from train import atomic_npz

DIM = 192
SHAPES = {
    'train': (
        '{S} sent {R} {N} credits.', '{R} received {N} credits from {S}.',
        '{S} gave {N} credits to {R}.', '{R} was given {N} credits by {S}.',
        'From {S}, {R} received {N} credits.', 'To {R}, {S} gave {N} credits.',
        '{S} handed {R} {N} credits.', '{R} accepted {N} credits from {S}.',
        '{N} credits came from {S} to {R}.', '{N} credits reached {R} from {S}.',
    ),
    'near': (
        '{S} sent over {N} credits to {R}.', '{R} received exactly {N} credits from {S}.',
        '{R} was finally given {N} credits by {S}.', 'From {S} came {N} credits for {R}.',
        '{R} quietly accepted {N} credits from {S}.', 'To {R} went {N} credits from {S}.',
        '{S} gave away {N} credits to {R}.', '{R} was sent {N} credits by {S}.',
    ),
    'unseen_verb': (
        '{S} remitted {N} credits to {R}.', '{R} acquired {N} credits from {S}.',
        '{R} was allocated {N} credits by {S}.', 'From {S} flowed {N} credits to {R}.',
        'Into {R} went {N} credits from {S}.', '{S} forwarded {R} {N} credits.',
        '{R} picked up {N} credits supplied by {S}.', '{S} disbursed {N} credits to {R}.',
    ),
    'unmarked': (
        '{S} tipped {R} {N} credits.', '{R} borrowed {N} credits off {S}.',
        '{R} pocketed {S}\'s {N} credits.', '{S} reimbursed {R} {N} credits.',
        '{S} gifted {R} {N} credits.', '{R} withdrew {S}\'s {N} credits.',
        '{R} took possession of {S}\'s {N} credits.', '{S} fronted {R} {N} credits.',
    ),
    'unsupported': (
        '{S} promised {R} {N} credits.', '{R} refused {N} credits from {S}.',
        '{R} was not given {N} credits by {S}.', 'If authorized, {S} might send {N} credits to {R}.',
        'From {S}, {R} expected to receive {N} credits.', '{S} quoted {R} {N} credits.',
        '{R} heard {N} credits were owed by {S}.', '{R} and {S} discussed {N} credits.',
    ),
}
NAMES = {
    'train': ('Ada','Bea','Chen','Diego','Enzo','Fara','Gail','Hugo'),
    'near': ('Iona','Jude','Kira','Luca','Mae','Nell','Otto','Pia'),
    'unseen_verb': ('Quinn','Rita','Sara','Tina','Uma','Vera','Will','Yara'),
    'unmarked': ('Zoe','Mila','Ravi','Noah','Omar','Esme','Lena','Nico'),
    'unsupported': ('Sue','Ruhi','Nora','Miro','Leo','Orla','Cris','Todd'),
}
SRC_MARK = {'from', 'outof'}
DST_MARK = {'to', 'into', 'for'}
PASSIVE = {'given','sent','allocated','supplied','issued'}


def features(text, names, anchored):
    names = {n.lower(): i for i,n in enumerate(names)}
    words = re.findall(r"[a-z]+|\d+", text.lower())
    tok = [f'person{names[w]}' if w in names else 'amount' if w.isdecimal() else w for w in words]
    tokens = tok + [' '.join(t) for t in zip(tok,tok[1:])]
    if anchored:
        for j,w in enumerate(tok):
            if not w.startswith('person'):
                continue
            if j:
                if tok[j-1] in SRC_MARK:
                    tokens.extend([f'from-anchor:{w}']*4)
                if tok[j-1] in DST_MARK:
                    tokens.extend([f'to-anchor:{w}']*4)
                if tok[j-1] == 'by' and PASSIVE.intersection(tok[:j]):
                    tokens.extend([f'by-passive:{w}']*4)
    vector = np.zeros(DIM,np.float32)
    for t in tokens:
        b = hashlib.blake2s(t.encode(), digest_size=4).digest()
        vector[int.from_bytes(b,'little')%DIM] += 1
    return vector


def examples(kind, count, seed, horizon):
    r = random.Random(seed)
    templates = SHAPES[kind]
    for episode in range(count):
        owners = tuple(r.sample(NAMES[kind], 4))
        initial = tuple(r.randrange(70,190) for _ in owners)
        target = r.randrange(len(owners))
        moves = []
        for j in range(horizon):
            sender, receiver = r.sample(owners,2)
            amount = r.randrange(1,15)
            form = templates[(episode+j)%len(templates)] if kind=='unsupported' else r.choice(templates)
            text = form.format(S=sender,R=receiver,N=amount)
            name_order = sorted((sender,receiver), key=text.index)
            moves.append((text,tuple(name_order),sender,receiver,amount))
        yield owners,initial,target,moves


def train(data, anchored, seed):
    moves = [x for _,_,_,story in data for x in story]
    x = np.array([features(sentence,order,anchored) for sentence,order,_,_,_ in moves])
    y = np.array([order.index(sender) for _,order,sender,_,_ in moves],np.float32)
    w = np.random.default_rng(seed).normal(0,.01,DIM).astype(np.float32)
    begin=time.perf_counter()
    for _ in range(120):
        p=1/(1+np.exp(-np.clip(x@w,-25,25)))
        w-=.35*((x.T@(p-y))/len(y)+.01*w)
    return w,time.perf_counter()-begin


def assess(data, predict, unsupported=False):
    out = Counter(episodes=0, events=0, events_right=0, exact_ledger=0, exact_query=0,
                  attempts_on_unsupported=0)
    for owners,initial,target,moves in data:
        chosen = list(initial)
        # Independent answer path: sum the signed true events per owner.
        oracle = [v+sum(amt*((b==n)-(a==n)) for _,_,a,b,amt in moves) for n,v in zip(owners,initial)]
        out['episodes'] += 1
        for text,order,sender,_,amount in moves:
            prediction = predict(text,order)
            out['events'] += 1
            if unsupported:
                out['attempts_on_unsupported'] += prediction is not None
            else:
                out['events_right'] += prediction == order.index(sender)
                if prediction is not None:
                    give = owners.index(order[prediction])
                    get = owners.index(order[1-prediction])
                    chosen[give] -= amount
                    chosen[get] += amount
        if not unsupported:
            out['exact_ledger'] += chosen==oracle
            out['exact_query'] += chosen[target]==oracle[target]
    return dict(out)


def run(out, weights):
    start = time.perf_counter()
    cpu = time.process_time()
    train_rows=list(examples('train',320,618013,6))
    panels={kind:list(examples(kind,200,65813+i*166,5)) for i,kind in enumerate(SHAPES) if kind!='train'}
    count={}
    models={}
    for seed in (7,23,47):
        for variant in ('bigram','directional'):
            w,t=train(train_rows, variant=='directional', seed)
            key=f'{variant}_{seed}'
            models[key]=w
            count[key]={'train_wall_s':t}
    atomic_npz(weights, models)
    with np.load(weights,allow_pickle=False) as f:
        for key in f.files:
            anchor=key.startswith('directional')
            w=f[key]
            count[key]['panels']={n:assess(rows,lambda s,o:int(features(s,o,anchor)@w>=0),
                                            unsupported=n=='unsupported') for n,rows in panels.items()}
    result=dict(trained=count, first_mentioned={n:assess(rows,lambda s,o:0,unsupported=n=='unsupported')
                                              for n,rows in panels.items()},
                wall_s=time.perf_counter()-start,cpu_s=time.process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,sort_keys=True,indent=2)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    a=p.parse_args()
    run(a.out,a.weights)
