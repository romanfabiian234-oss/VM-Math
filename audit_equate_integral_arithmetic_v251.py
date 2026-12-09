"""Admission of exact integral decimal AWPNLI without rounding or reads of private data."""
import argparse,json,re
from fractions import Fraction
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from audit_equate_single_flip_v250 import PINS,REV
from audit_amwp_numeric_intervention_v241 import PINS as PREV
from experiment_queue import atomic
P=re.compile(r'(?<![\w+\-.])(?:0|[1-9]\d{0,6})(?:\.\d{1,5})?(?!\w|[.,]\d)')
TOK=re.compile(r"[a-z]+(?:['’][a-z]+)?|<num>|[^\w\s]")
def norm(s):return ' '.join(s.casefold().split())
def parse(s):
 ns=norm(s);ms=[Fraction(m[0]) for m in P.finditer(ns)];masked=P.sub('<num>',ns)
 if any(x.denominator!=1 for x in ms) or any(ch.isdigit() for ch in masked):return None,()
 if '%' in masked or '/' in masked:return None,()
 return ' '.join(TOK.findall(masked)),tuple(int(x) for x in ms)
def canonical(s):
 ns=norm(s)
 ns=P.sub(lambda m:str(Fraction(m[0])),ns)
 return ' '.join(re.findall(r"[a-z0-9]+",ns))
def deriv(x,y):return (x+y,x-y,y-x)
def build(root,old):
 raw=(root/'AWPNLI.jsonl').read_bytes();assert sha256(raw).hexdigest()==PINS['AWPNLI']
 seen=set()
 for nm in ('multiArith','gsm8k'):
    b=(old/(nm+'.json')).read_bytes()
    assert sha256(b).hexdigest()==PREV[nm]
    for q in json.loads(b):
      whole=canonical(q['question']);parts=re.split(r'[.!?]\s+',q['question'].strip())
      seen.add(whole)
      if len(parts)>=2:seen.add(canonical(' '.join(parts[:-1])))
 c=Counter();p=defaultdict(set);qcount=defaultdict(set);pairs={}
 for ln in raw.splitlines():
    w=json.loads(ln);c['source_rows']+=1
    premise=norm(w['sentence1']); hyp=norm(w['sentence2'])
    canon=canonical(premise)
    if canon in seen:c['prior_overlap_rows']+=1;continue
    pt,pn=parse(premise);ht,hn=parse(hyp)
    c['parsed_premise']+=pt is not None
    if pt is None or ht is None or len(pn)!=2 or len(hn)!=1:continue
    if not re.search(r'<num>',ht):continue
    p[(canon,ht)].add((w['gold_label'],hn[0],pt,pn))
 for (premise,hs),seq in p.items():
    if len(seq)!=2:continue
    e=[x for x in sorted(seq) if x[0]=='entailment'];n=[x for x in sorted(seq) if x[0]=='contradiction']
    if len(e)!=1 or len(n)!=1 or e[0][2:]!=n[0][2:] or e[0][1]==n[0][1]:continue
    _,gold,pt,pn=e[0]; dec=deriv(*pn);opts=[i for i,k in enumerate(dec) if k==gold]
    if len(opts)!=1:continue
    pairs.setdefault(premise,[]).append((pt,pn,opts[0],gold,n[0][1]))
 rows=[a[0] for _,a in sorted(pairs.items()) if len(a)==1]
 for row in rows:c['operation_'+str(row[2])]+=1
 return dict(counts=dict(c),roots=len(rows),admitted=len(rows)>=60 and sum(r[2]!=0 for r in rows)>=15,seal=sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest(),revision=REV),rows
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','overlap','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=[1]);a=p.parse_args()
 atomic(a.out,build(a.root,a.overlap)[0])
