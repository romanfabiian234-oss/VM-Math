"""Verify every substantive ProofWriter Depth-3 answer by replay."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time

from proofwriter_owa import decide,opposite,parse_query,parse_theory
from proofwriter_probe import SELECTED,label
from proofwriter_why import replay,trace,tracked


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('source',type=Path)
    a.add_argument('--out',type=Path,required=True)
    q=a.parse_args()
    t,cpu=perf_counter(),process_time()
    out=Counter(queries=0,labels_matched=0,replayed=0,total_steps=0,max_steps=0)
    digest=sha256()
    with q.source.open('rb') as source:
        for raw in source:
            digest.update(raw)
            x=json.loads(raw)
            facts,rules=parse_theory(x['theory'],wide=True)
            goals=[(parse_query(v['question'],wide=True),label(v['answer'])) for v in x['questions'].values()]
            material,proofs=tracked(facts,rules,tuple(a for a,b in goals))
            for goal,expected in goals:
                got=decide(material,goal)
                out['queries']+=1
                out['labels_matched']+=expected==got
                out[got]+=1
                if got in ('proved','refuted'):
                    use=goal if got=='proved' else opposite(goal)
                    plan=trace(proofs,use)
                    out['replayed']+=replay(facts,rules,use,plan)
                    out['total_steps']+=len(plan)
                    out['max_steps']=max(out['max_steps'],len(plan))
    if digest.hexdigest()!=SELECTED['depth3']:
        raise ValueError('changed test data')
    q.out.write_text(json.dumps(dict(counts=out,source_sha256=SELECTED['depth3'],
                   cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                   peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                   indent=2,sort_keys=True)+'\n')
    assert out['queries']==out['labels_matched']
    assert out['replayed']==out['proved']+out['refuted']


if __name__=='__main__':
    main()
