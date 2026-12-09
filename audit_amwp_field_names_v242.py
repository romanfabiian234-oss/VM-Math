"""Classify actual changed slot cardinalities, independently of M1/M2/M3 labels."""
import argparse,json
from hashlib import sha256
from collections import Counter
from pathlib import Path
from audit_amwp_numeric_intervention_v241 import signature,build,PINS
from experiment_queue import atomic
def audit(root):
 raw=(root/'generated_adversarial_examples.json').read_bytes()
 assert sha256(raw).hexdigest()==PINS['generated_adversarial_examples']
 data=json.loads(raw)
 categories=('M1','M2','M3'); counts={k:Counter() for k in categories}
 for group in data.values():
    sig0,n0=signature(group['Originals'][0])
    if sig0 is None:continue
    for k in categories:
        for text,v in group[k]:
            sig,n=signature(text)
            if sig!=sig0 or len(n)!=len(n0):
                counts[k]['text_or_slot_mismatch']+=1;continue
            c=sum(x!=y for x,y in zip(n,n0))
            counts[k][str(c)]+=1
 nested={k:build(root,k) for k in categories}
 return dict(raw_changed_slot_counts={k:dict(v) for k,v in counts.items()},strict_category_seals=nested,
             admitted=any(v['admitted'] for v in nested.values()))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--threads',required=True,type=int,choices=[1])
 a=p.parse_args();atomic(a.out,audit(a.root))
