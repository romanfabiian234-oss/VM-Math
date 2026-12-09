"""Scope read-only from the original FormalGeo data tar; never import its code."""
import argparse,json,re,tarfile
from collections import Counter
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
PIN={'formalgeo7k_v1.tar.gz':'c2e60b69aa01bfd8ecebd55f0a09a05177f2a083d572e5e2e96ff683db09ba15',
'formalgeo-imo_v1.tar.gz':'0174211d3e3205488d02937f6083bda62110c2013d81e4c4738bded85e05cf7b'}
ROW=re.compile(r'\./problems/[1-9]\d*\.json')
BASE=re.compile(r'Geometry3k-(\d+)$')
OTHER=re.compile(r'(GeoQA(?:-angle)?)-(\d+)$')
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def records(p):
    assert digest(p)==PIN[p.name]
    with tarfile.open(p,'r|gz') as z:
        for m in z:
            if not m.isfile() or not ROW.fullmatch(m.name):continue
            if not 0<m.size<=1<<20:raise ValueError('member size')
            r=json.load(z.extractfile(m))
            assert int(r['problem_id'])==int(m.name.rsplit('/',1)[1][:-5])
            yield r
def source(r,imo=False):
    if imo:return 'imo'
    s=r['source']
    if m:=BASE.fullmatch(s):
        i=int(m[1])
        return 'ge3-train' if i<=2100 else 'ge3-validation' if i<=2400 else None
    if m:=OTHER.fullmatch(s):return m[1]
    return 'unknown'
def edges(seq,dag):
    if not seq or len(set(seq))!=len(seq) or set(dag)-set(seq)-{'START'}:raise ValueError('nodes')
    def validate(xs):
        if not isinstance(xs,list) or len(set(xs))!=len(xs) or set(xs)-set(seq):raise ValueError('edges')
    for xs in dag.values():validate(xs)
    start=set(dag.get('START',[]))
    e={(p,c) for p,ls in dag.items() if p!='START' for c in ls}
    incoming={c for p,c in e}
    if set(seq)-incoming!=start:raise ValueError('source')
    rank={k:i for i,k in enumerate(seq)}
    if any(rank[p]>=rank[c] for p,c in e):raise ValueError('order')
    return e,start
def audit(root):
    ct={};excluded=0
    for f in PIN:
        imo='imo' in f; rows=0
        for r in records(root/f):
            rows+=1;s=source(r,imo)
            if s is None:excluded+=1;continue
            c=ct.setdefault(s,Counter());c['rows']+=1
            seq=r['theorem_seqs'];dag=r['theorem_seqs_dag']
            if not seq:continue
            c['nonempty_proof']+=1
            try:e,start=edges(seq,dag)
            except ValueError:continue
            c['linearization_consistent']+=1
            if len(seq)>=3 and e:
                c['at_least_three_steps_and_precedence']+=1
                if len(start)>1:c['several_initial_steps_with_dependencies']+=1
        assert rows==(18 if imo else 6981)
    return dict(sources={s:dict(c) for s,c in ct.items()},original_geometry_test_excluded=excluded,
      source_checksums=PIN,fit_admitted=False,
      scope='exact authored precedence consistency only; graph is provided, not newly proven')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    assert edges(['a','b','c'],{'START':['a','b'],'b':['c']})==({('b','c')},{'a','b'})
    atomic(a.out,audit(a.source))
