"""Reference-only experiment: are all missing facts equally costly to proof?"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from natlang_atoms import DIAGNOSTIC
from proofwriter_formal import closure_ref,parse_fact,parse_rule
from proofwriter_owa import decide
from proofwriter_probe import SELECTED,label


def support(facts,rules,queries):
    s=closure_ref(tuple(facts),rules,tuple(q for q,ref in queries))
    return sum(decide(s,q)==ref for q,ref in queries if ref in ('proved','refuted'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    t,cpu=perf_counter(),process_time()
    rng=random.Random(634918)
    scan=sha256()
    result=Counter(theories=0,meaningful_queries=0,total_oracle_facts=0,
                   theory_sensitive_to_fact_removal=0,never_critical_facts=0)
    with a.source.open('rb') as f:
        for line in f:
            scan.update(line)
            d=json.loads(line)
            if d['id'] in DIAGNOSTIC:continue
            facts=tuple(dict.fromkeys(parse_fact(r['representation']) for r in d['triples'].values()))
            rs=tuple(parse_rule(r['representation']) for r in d['rules'].values())
            qs=tuple((parse_fact(r['representation']),label(r['answer'])) for r in d['questions'].values())
            s=support(facts,rs,qs)
            result['theories']+=1
            result['meaningful_queries']+=s
            result['total_oracle_facts']+=len(facts)
            if not facts:
                continue
            influence={k:s-support(facts[:k]+facts[k+1:],rs,qs) for k in range(len(facts))}
            result['theory_sensitive_to_fact_removal']+=max(influence.values())>0
            result['never_critical_facts']+=sum(x==0 for x in influence.values())
            result['max_single_fact_loss_over_theories']+=max(influence.values())
            result['min_single_fact_loss_over_theories']+=min(influence.values())
            for fraction in (25,50,75):
                take=max(1,(fraction*len(facts)+99)//100)
                for j in range(4):
                    subset=tuple(facts[i] for i in rng.sample(range(len(facts)),take))
                    result[f'random_{fraction}_total_support_across_four_replicates']+=support(subset,rs,qs)
                cheap=sorted(influence,key=lambda k:(-influence[k],k))[:take]
                result[f'oracle_priority_{fraction}_support']+=support(tuple(facts[k] for k in cheap),rs,qs)
    if scan.hexdigest()!=SELECTED['natlang']:
        raise ValueError('official bytes changed')
    a.out.write_text(json.dumps(dict(diagnostic='formal premises and rules, not learned output',
                         counts=result,excluded=sorted(DIAGNOSTIC),sha256=SELECTED['natlang'],
                         cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                         peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                         indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
