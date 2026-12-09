"""Cross-source feasibility of learning annotated proof prerequisites, not solving proofs."""
import argparse, re
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from audit_formalgeo_proof_source_v266 import records,source,edges
from experiment_queue import atomic
TH=re.compile(r'([a-z_]+)\((\d+),([A-Z]+(?:,[A-Z]+)*)\)')
def token(x):
    m=TH.fullmatch(x)
    if not m:raise ValueError('non-latin theorem operand')
    return m[1],int(m[2]),tuple(m[3].split(','))
def reachable(seq,es):
    p={x:set() for x in seq}
    for a,b in es:p[a].add(b)
    for a in reversed(seq):
        for b in tuple(p[a]):p[a].update(p[b])
    return p
def points(a):return set(''.join(a))
def match(r):
    seq=r['theorem_seqs']
    if not 3<=len(seq)<=18:raise ValueError('length')
    es,_=edges(seq,r['theorem_seqs_dag'])
    p=reachable(seq,es)
    toks={x:token(x) for x in seq}
    def overlap(a,b):return len(points(toks[a][2])&points(toks[b][2]))
    pairs=[]
    for a in seq:
        # Same theorem name, branch and arg arity, shared point COUNT and total point
        # count in both candidates. Positive is direct edge; negative incomparable.
        def sig(b):return (*toks[b][:2],len(toks[b][2]),overlap(a,b),len(points(toks[b][2])))
        cand=defaultdict(lambda:([],[]))
        for b in seq:
            if (a,b) in es:cand[sig(b)][0].append(b)
            elif a!=b and b not in p[a] and a not in p[b]:cand[sig(b)][1].append(b)
        for x,y in cand.values():
            pairs.extend((a,b,c) for b in x for c in y)
    if not pairs:raise ValueError('no matched contrast')
    return sorted(pairs)
def identity(r):
    return (tuple(sorted(r['construction_cdl'])),tuple(sorted(set(r['text_cdl']+r['image_cdl']))),r['goal_cdl'])
def run(root):
    ct={}; first={}; ds={}; hist={}
    for r in records(root/'formalgeo7k_v1.tar.gz'):
        s=source(r)
        if s not in ('GeoQA','ge3-validation'):continue
        old=identity(r);c=ct.setdefault(s,Counter());c['source']+=1
        first.setdefault(s,set()).add(old)
        try:p=match(r)
        except ValueError:continue
        ds.setdefault(s,{})[old]=(r['problem_id'],p)
        c['matched_rows']+=1
    seals={}
    for s,x in ds.items():
        excluded=first['GeoQA'] if s=='ge3-validation' else set()
        rows=[v for k,v in x.items() if k not in excluded]
        c=ct[s];c['distinct_unexcluded_fact_goal_roots']=len(rows)
        c['paired_contrasts']=sum(len(v[1]) for v in rows)
        seals[s]=sha256(repr(sorted(rows)).encode()).hexdigest()
    return dict(counts={s:dict(c) for s,c in ct.items()},seals=seals,
        fit_admitted=ct['GeoQA']['distinct_unexcluded_fact_goal_roots']>=40 and ct['ge3-validation']['distinct_unexcluded_fact_goal_roots']>=25,
        scope='gold DAG contrast feasibility only; no novel theorem or absence-of-dependency-in-all-proofs claim')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    assert match(dict(theorem_seqs=['other(1,AB)','step(1,AC)','step(1,AD)'],theorem_seqs_dag={'START':['other(1,AB)','step(1,AD)'],'other(1,AB)':['step(1,AC)']}))==[('other(1,AB)','step(1,AC)','step(1,AD)')]
    atomic(a.out,run(a.source))
