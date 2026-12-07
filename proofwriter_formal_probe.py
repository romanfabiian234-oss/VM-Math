"""Separate oracle replay of annotations from text-only proof execution."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

from proofwriter_formal import closure_ref,parse_fact,parse_rule
from proofwriter_owa import closure,decide,parse_query,parse_theory,Unsupported
from proofwriter_probe import SELECTED,label


def audit(base,out):
    start,cpu=perf_counter(),process_time()
    report={}
    for k,expected in SELECTED.items():
        r=Counter(theories=0,questions=0,annotation_correct=0,annotation_unsupported=0,
                  text_parseable_theories=0,text_progs_match=0,text_fixedpoints_match=0,
                  text_query_atoms_match=0)
        err=Counter()
        digest=sha256()
        with (base/f'{k}.jsonl').open('rb') as f:
            for raw in f:
                digest.update(raw)
                d=json.loads(raw)
                rows=d['questions']
                r['theories']+=1
                r['questions']+=len(rows)
                try:
                    fs=tuple(parse_fact(x['representation']) for x in d['triples'].values())
                    rs=tuple(parse_rule(x['representation']) for x in d['rules'].values())
                    qs={i:parse_fact(x['representation']) for i,x in rows.items()}
                except (ValueError,KeyError,TypeError) as e:
                    r['annotation_unsupported']+=len(rows)
                    err[str(e)]+=1
                    continue
                truth=closure_ref(fs,rs,tuple(qs.values()))
                r['annotation_correct']+=sum(decide(truth,q)==label(rows[i]['answer']) for i,q in qs.items())
                try:
                    atoms,edges=parse_theory(d['theory'],wide=True)
                    tq={key:parse_query(x['question'],wide=True) for key,x in rows.items()}
                    computed=closure(atoms,edges,extra=tuple(tq.values()))
                except Unsupported:
                    continue
                r['text_parseable_theories']+=1
                ctrl={(frozenset(a),h) for a,h in ((r.body,r.head) for r in rs)}
                norm={(frozenset(r.body),r.head) for r in edges}
                r['text_progs_match']+=set(atoms)==set(fs) and norm==ctrl
                r['text_fixedpoints_match']+=computed==truth
                r['text_query_atoms_match']+=sum(v==qs[key] for key,v in tq.items())
        if digest.hexdigest()!=expected:
            raise ValueError('official bytes changed')
        report[k]=dict(counts=r,annotation_errors=err,sha256=expected)
    out.write_text(json.dumps(dict(panels=report,cpu_s=process_time()-cpu,wall_s=perf_counter()-start,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.data,a.out)
