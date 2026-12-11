"""Frozen transparent output router; text fitness is evaluated separately from arithmetic."""
import argparse
import re
from collections import Counter
from pathlib import Path
from experiment_queue import atomic

LAW = {
    'srs': r'equally likely (?:subsets|ordered (?:pairs|draws))|simple random sample',
    'iid': r'\bindependent(?:ly)?\b.*\bwith replacement\b|\bwith replacement\b.*\bindependent(?:ly)?\b',
    'marginals': r'\b(?:each|both) (?:position|draw)s?\b.*\buniform\w*\b|\bmarginals?\b.*\buniform\w*\b',
}


def classify(t):
    t=t.lower()
    if not re.search(r'\b(draw\w*|sampl\w*|pick\w*|select\w*)\b',t):
        return 'abstain'
    hits=[k for k,r in LAW.items() if re.search(r,t)]
    if 'srs' in hits and 'iid' in hits:
        return 'abstain'
    law='srs' if 'srs' in hits else 'iid' if 'iid' in hits else hits[0] if hits else None
    if re.search(r'\b(guarantee|force\w*|regardless|every possible)\b',t):
        if re.search(r'\b(probability|odds|chance)\b',t):
            return 'abstain'
        if re.search(r'\b(counterexample|witness|exhibit|example)\b',t):
            return 'adverse_witness'
        return 'guarantee'
    if not re.search(r'\b(probability|odds|chance)\b',t):
        return 'abstain'
    if re.search(r'\b(minimum|fewest|least)\b',t) and re.search(r'\b(?:minimum|fewest|least)\s+(?:sample|draw|number)',t):
        return 'threshold_'+law if law in ('srs','iid') else 'abstain'
    if re.search(r'\b(range|bounds|interval)\b',t):
        return 'range' if law=='marginals' else 'abstain'
    return 'p_'+law if law in ('srs','iid') else 'abstain'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--panel',type=Path,required=True)
    a=p.parse_args()
    import json
    rows=json.loads(a.panel.read_text())
    counts=Counter()
    errors=[]
    for t,y,domain in rows:
        p=classify(t)
        base='guarantee' if 'guarantee' in t.lower() else 'p_srs'
        counts[domain+'_rows']+=1
        counts[domain+'_frozen_correct']+=p==y
        counts[domain+'_baseline_correct']+=base==y
        counts[domain+'_incorrect_confident']+=p not in (y,'abstain')
        if p!=y:
            errors.append(dict(index=sum(v for k,v in counts.items() if k.endswith('_rows')),expected=y,output=p,domain=domain))
    atomic(a.out,dict(route='sampling_answer_contract_frozen',counts=dict(counts),errors=errors))


if __name__=='__main__':
    main()
