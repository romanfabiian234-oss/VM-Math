"""Pure author data audit; no execution of dataset scripts or inferred labels."""
import argparse,json,re
from itertools import combinations
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from audit_amwp_numeric_intervention_v241 import signature,norm
from experiment_queue import atomic
REV='3f19e77c119940ebcfb4b77d19bbdd82180faa01'
PINS={'NewsNLI':'440f564f0513c5c8d3c8997da661977aed85c8fb1f5450adbf1de1824073e80f',
'RTE_Quant':'fb4245022b9d3c3b8a3e188c9fdbce33755dca2cfdee438add5aff7b0d98fbaa',
'AWPNLI':'61e2d96d0ce9588d3e82e878b796748be690ddf84dce7466e15391f34639140e'}
def build(root):
 result={};groups={}
 for k,h in PINS.items():
    raw=(root/(k+'.jsonl')).read_bytes();assert sha256(raw).hexdigest()==h
    c=Counter();seen=defaultdict(list);paired=defaultdict(list)
    for ln in raw.splitlines():
        obj=json.loads(ln);c['source_rows']+=1
        y=obj['gold_label']
        if k!='AWPNLI' and obj.get('annotator_labels',[]).count(y)<4:continue
        c['label_admitted_rows']+=1
        t=norm(obj['sentence1']);txt=norm(obj['sentence2'])
        ps,pn=signature(t);hs,hn=signature(txt)
        if ps is None or hs is None or len(pn)<2 or len(hn)!=1:continue
        seen[t,hs].append((y,hn[0],txt,pn))
    for (p,q),seq in seen.items():
        for a,b in combinations(seq,2):
            if a[1]==b[1] or {a[0],b[0]} not in ({'entailment','neutral'},{'entailment','contradiction'}):continue
            yes,no=(a,b) if a[0]=='entailment' else (b,a)
            # Keep the original relation term, never collapse neutral to false.
            paired[p].append((q,yes[1],no[1],no[0],yes[2],no[2],yes[3]))
            c['opposite_pairs']+=1
    result[k]=dict(c,paired_independent_premises=len(paired),seal=sha256(json.dumps(sorted(paired.items()),separators=(',',':')).encode()).hexdigest())
    groups[k]=paired
 return dict(revision=REV,splits=result,natural_admitted=sum(result[k]['paired_independent_premises'] for k in ('NewsNLI','RTE_Quant'))>=25,synthetic_admitted=result['AWPNLI']['paired_independent_premises']>=40),groups
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--threads',required=True,type=int,choices=[1]);a=p.parse_args()
 atomic(a.out,build(a.root)[0])
