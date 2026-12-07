"""Text-only ProofWriter test; no formal labels or proofs go into inference."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

from proofwriter_owa import Unsupported,closure,decide,parse_query,parse_theory
from proofwriter_probe import SELECTED,label

DIAG={'AttNoneg-OWA-D3-1633','AttNonegNatLang-OWA-291'}


def audit(root,out,parser=parse_theory,diagnostic=DIAG,query_parser=parse_query):
    start,cpu=perf_counter(),process_time()
    report={}
    for kind,expected in SELECTED.items():
        counters=Counter()
        lower=Counter()
        faults=Counter()
        error=Counter()
        matrix=Counter()
        digest=sha256()
        with (root/f'{kind}.jsonl').open('rb') as f:
            for row in f:
                digest.update(row)
                data=json.loads(row)
                counters['theories']+=1
                queries={}
                for key,x in data['questions'].items():
                    try: queries[key]=query_parser(x['question'])
                    except Unsupported: pass
                try:
                    a,b=parser(data['theory'])
                    result=closure(a,b,extra=tuple(queries.values()))
                    failure=None
                except Unsupported as e:
                    result=None
                    failure=str(e)
                for key,question in data['questions'].items():
                    ref=label(question['answer'])
                    got='unsupported' if result is None or key not in queries else decide(result,queries[key])
                    if got=='unsupported':
                        faults[failure or 'unsupported question']+=1
                    # Publish IDs and error counts, not the source text or gold record.
                    if got!='unsupported' and got!=ref:
                        error[f"{data['id']}:{key}"]+=1
                    c=Counter(questions=1)
                    c[got]+=1
                    c['correct']+=got==ref
                    counters.update(c)
                    matrix[f'{ref}->{got}']+=1
                    if data['id'] not in diagnostic:
                        lower.update(c)
        if digest.hexdigest()!=expected:
            raise ValueError('official bytes changed')
        report[kind]=dict(counts=counters,excluding_inspected=lower,unsupported_causes=faults,
                          attempted_error_ids=error,matrix=matrix,sha256=expected)
    data=dict(panels=report,excluded_theory_ids=sorted(diagnostic),cpu_s=process_time()-cpu,
              wall_s=perf_counter()-start,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(data,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.data,a.out)
