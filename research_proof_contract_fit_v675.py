"""Frozen test of connective direction, as one layer of text-to-plan."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from experiment_queue import atomic

GROUPS = {
    'pq':['If P holds, prove Q.', 'Show that P implies Q.', 'Assume P and deduce Q.',
          'P is sufficient for Q.', 'Q is necessary for P.', 'P only if Q.',
          'P cannot be true unless Q is true.', 'Q whenever P.', 'Is P enough to conclude Q?'],
    'qp':['If Q holds, prove P.', 'Show that Q implies P.', 'Assume Q and deduce P.',
          'Q is sufficient for P.', 'P is necessary for Q.', 'Q only if P.',
          'Q cannot be true unless P is true.', 'P whenever Q.', 'Is Q enough to conclude P?'],
    'both':['Show P if and only if Q.', 'Prove P and Q are equivalent.', 'Establish P iff Q.',
            'Prove the implications between P and Q in both directions.',
            'P is necessary and sufficient for Q.', 'Show Q exactly when P.'],
    'abstain':['Give one example where P and Q are true.', 'Compare P and Q numerically.',
               'Give a truth table for P or Q.', 'Check whether P and Q can both hold.',
               'Compute how many cases satisfy P but not Q.', 'State P and Q without proof.']
}
LABELS=list(GROUPS)


def feats(text):
    words=['@']+re.findall(r'[a-z]+',text.lower())+['$']
    bag=set(words)
    for i in (2,3):
        bag.update(' '.join(words[k:k+i]) for k in range(len(words)-i+1))
    row=np.zeros(256)
    for item in bag:
        v=hashlib.blake2s(item.encode(),digest_size=2).digest()
        row[v[0]]+=1 if v[1]&1 else -1
    return row/max(1,np.linalg.norm(row))


def symbolic(t):
    t=t.lower()
    if re.search(r'if and only if|\biff\b|equivalent|exactly when|necessary and sufficient',t):
        return 'both'
    pats=[(r'\bif\s+([pq])\b.+?\b([pq])\b',False),
          (r'\b([pq])\b.*?\b(?:implies|is sufficient for|only if)\b.*?\b([pq])\b',False),
          (r'\b([pq])\b.*?\b(?:is necessary for|whenever)\b.*?\b([pq])\b',True)]
    for p,swap in pats:
        m=re.search(p,t)
        if m and m[1]!=m[2]:
            return m[2]+m[1] if swap else m[1]+m[2]
    return 'abstain'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    a=p.parse_args()
    train=[(prefix+t+suffix,y) for y,ls in GROUPS.items() for t in ls
           for prefix,suffix in (('', ''),('For this exercise, ',''),('', ' Justify your answer.'))]
    x=np.stack([feats(t) for t,_ in train])
    y=np.eye(4)[[LABELS.index(y) for _,y in train]]
    w=x.T@np.linalg.solve(x@x.T+0.12*np.eye(len(x)),y)
    scores=Counter(); wrong_dir=Counter()
    for t,expected,group in json.loads(a.panel.read_text()):
        scores[group+'_n']+=1
        answers=[LABELS[int(np.argmax(feats(t)@w))],symbolic(t),
                 'both' if re.search(r'if and only if|\biff\b',t.lower()) else 'pq']
        for m,o in zip(('ridge','symbolic','direct'),answers):
            scores[group+'_'+m]+=o==expected
            wrong_dir[group+'_'+m]+=o in ('qp','pq') and expected in ('pq','qp') and o!=expected
    atomic(a.out,dict(route='frozen_proof_goal_connectives',train_original=len(train),
                      fit_count=1,joint_direction_correct=dict(scores),reversed=dict(wrong_dir)))


if __name__=='__main__':
    main()
