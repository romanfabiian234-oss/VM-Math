"""Frozen raw-role models and narrow clause parser on count-matched provenance contrasts."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

import torch
from conditional_roles_v154 import net, scores, tensor
from experiment_queue import atomic

STATUS = re.compile(r'\b(current|valid|retired|historical)\b')
LIMIT = re.compile(r'\b(threshold|cutoff)\b')
NUM = re.compile(r'\b\d+\b')

def parser(text):
    observed = []
    threshold = []
    index = 0
    for clause in text.split('. '):
        n = len(NUM.findall(clause))
        if n == 1:
            matches = STATUS.findall(clause)
            if LIMIT.search(clause):
                threshold.append(index+1)
            if len(matches)==1 and matches[0] in ('current','valid'):
                observed.append(index+1)
        index += n
    return (observed[0] if len(observed)==1 else 0,
            threshold[0] if len(threshold)==1 else 0)

def panel():
    rng = random.Random(57238)
    templates = [
        ('the log marks {v} as {s}', 'the threshold is {v}', 'current', 'historical'),
        ('{s} probe value: {v}', 'use cutoff {v}', 'valid', 'retired'),
        ('{v} is {s} as of today', 'apply the cutoff of {v}', 'accepted', 'superseded'),
        ('the archive says {v} is {s}', 'the threshold is {v}', 'not retired', 'not valid'),
    ]
    rows = []
    for family,(clause,limit,yes,no) in enumerate(templates):
        for group in range(12):
            t = rng.randint(3000, 5000)
            x,y=t-rng.randint(1,50),t+rng.randint(1,50)
            order = [0,1,2]
            rng.shuffle(order)
            ix={k:order.index(k)+1 for k in order}
            for case, marks in enumerate(((yes,no),(no,yes),(yes,yes),(no,no))):
                strings = [clause.format(v=x,s=marks[0]),clause.format(v=y,s=marks[1]),limit.format(v=t)]
                rows.append(('. '.join(strings[j] for j in order), (ix[case] if case<2 else 0,ix[2]),
                             case if case<2 else None,(family,group),case,False))
    return rows

def score(rows,pred,values):
    c=Counter(); groups={}
    for row,(ob,cut),v in zip(rows,pred,values,strict=True):
        _,slots,branch,group,case,_=row
        got=None if not ob or not cut else int(v[ob]>=v[cut])
        correct=(ob,cut)==slots
        c['roles_exact']+=correct; c['branch_exact']+=got==branch
        c[f'family_{group[0]}_exact']+=correct; c[f'case_{case}_exact']+=correct
        groups[group]=groups.get(group,True) and correct
    return dict(c,all_four=sum(groups.values()))

def run(a):
    rows=panel()
    if a.mode=='diag':
        r=json.loads((a.state/'v157-provenance-held.json').read_text())
        atomic(a.out,dict(unsupported=r['results']['grammar']['family_2_exact']+r['results']['grammar']['family_3_exact'],
                          explicit=r['results']['grammar']['family_0_exact']+r['results']['grammar']['family_1_exact'],
                          scope='localized evidence only; no qualification on corpus transfer'))
        return
    results={}
    for arm in ('position','local'):
        x,m,y,values=tensor(rows,arm)
        for seed in (37,83):
            p=a.state/f'v154-roles-{arm}-{seed}'
            w=p/'weights.pt'
            if hashlib.sha256(w.read_bytes()).hexdigest()!=json.loads((p/'result.json').read_text())['weights_sha256']:
                raise ValueError('frozen weights changed')
            model=net().eval();model.load_state_dict(torch.load(w,weights_only=True))
            with torch.inference_mode():pred=scores(model,x,m).argmax(1).tolist()
            results[f'{arm}-{seed}']=score(rows,pred,values)
    results['grammar']=score(rows,[parser(r[0]) for r in rows],values)
    atomic(a.out,dict(rows=len(rows),groups=len(rows)//4,results=results,panel_sha256=hashlib.sha256(repr(rows).encode()).hexdigest(),
                       gap=(results['grammar']['family_0_exact']+results['grammar']['family_1_exact'])-(results['grammar']['family_2_exact']+results['grammar']['family_3_exact'])))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('out','state'):p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--mode',choices=('eval','diag'),required=True)
    p.add_argument('--threads',type=int,required=True,choices=(1,))
    a=p.parse_args();torch.set_num_threads(a.threads);run(a)
