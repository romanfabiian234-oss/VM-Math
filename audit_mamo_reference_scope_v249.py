"""Analyze original MAMO field provenance, not parse or execute benchmark code."""
import argparse,json,re
from collections import Counter
from pathlib import Path
from hashlib import sha256
from audit_nl4opt_bound_scope_v246 import PINS as NL
from experiment_queue import atomic
REV='0997d82e5ce7179d53473445211860e3812e10c6'
PINS={'easy':'b37ae7d9fc0b8c39e172d070aed84e600549407886ef970083c0f6cadc2e60a6','complex':'f687c0242a27627a022c40801926f7398dcc021fe0cf72c65c7f48c5f1a37c25'}
def flat(s):return ' '.join(re.findall(r"[a-z0-9]+",s.casefold()))
def audit(root,nl):
 known=set()
 for k,h in NL.items():
    src=(nl/(k+'.jsonl')).read_bytes();assert sha256(src).hexdigest()==h
    for ln in src.splitlines():known.add(flat(next(iter(json.loads(ln).values()))['document']))
 out={}
 for k,h in PINS.items():
    src=(root/(k+'.jsonl')).read_bytes();assert sha256(src).hexdigest()==h;c=Counter()
    seen=set()
    for ln in src.splitlines():
        row=json.loads(ln); names=set(row);c['rows']+=1
        x=flat(row['Question']);c['duplicate_question']+=x in seen;seen.add(x)
        c['exact_nl4opt_overlap']+=x in known
        c['strict_numeric_answer']+=bool(re.fullmatch(r'[+\-]?(?:0|[1-9]\d*)(?:\.\d+)?',str(row.get('Answer','')).strip()))
        accepted={'constraints','model','equation','formula','program'}&{p.casefold() for p in names}
        c['reference_program_field']+=bool(accepted)
        c['physical_evidence_field']+=bool({'spans','evidence','offsets'}&{p.casefold() for p in names})
    out[k]=dict(c)
 return dict(revision=REV,splits=out,admitted=any(v['reference_program_field'] and v['physical_evidence_field'] for v in out.values()))
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','nl','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',type=int,required=True,choices=[1]);a=p.parse_args()
 atomic(a.out,audit(a.root,a.nl))
