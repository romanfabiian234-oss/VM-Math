"""Neural proposal in an externally parsed exercise with exact witness checks."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
import zipfile
import numpy as np

from learned_proof import symbolic
from pronto_horn import Unsupported,parse_problem
from pronto_horn_probe import SHA,SOURCE,REF
from proof_witness import replay,select


def encode(context,query):
    rules,facts,goals=parse_problem(context,query)
    entities=tuple(sorted({x for x,_ in (*facts,*goals)}))
    names={}
    def address(k):
        return names.setdefault(k,len(names))
    initial={address(('atom',x,v)) for x,v in facts}
    finish=tuple(address(('atom',x,v)) for x,v in goals)
    graph=[]
    for p in entities:
        for i,r in enumerate(rules):
            cond=tuple(address(('atom',p,x)) for x in r.antecedent)
            acc=cond[0]
            for j,x in enumerate(cond[1:]):
                z=address(('conjunction',p,i,j))
                graph.append((acc,x,z))
                acc=z
            for x in r.consequent:
                graph.append((acc,None,address(('atom',p,x))))
    opposite=tuple((v,names[k[0],k[1],(k[2][0],not k[2][1])])
                   for k,v in names.items() if k[0]=='atom' and (k[0],k[1],(k[2][0],not k[2][1])) in names)
    return len(names),initial,tuple(graph),finish,opposite


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:raise ValueError('wrong archive')
    t,cpu=perf_counter(),process_time()
    out=Counter(rows=0,unsupported=0,proofs=0,unresolved=0,inconsistent=0,
                verified_replays=0,whole_rules=0,proof_rules=0,exact_symbols=0)
    with np.load(a.weights,allow_pickle=False) as f:
        weights=tuple(f[f's7_full_{i}'] for i in range(4))
    with zipfile.ZipFile(a.archive) as z:
        for member in sorted(x for x in z.namelist() if x.endswith('.json')):
            for row in json.loads(z.read(member)).values():
                v=row['test_example']
                out['rows']+=1
                try:
                    n,g,s,q,opp=encode(v['question'],v['query'])
                except Unsupported:
                    out['unsupported']+=1
                    continue
                truth=symbolic(n,g,s)
                if any(a in truth and b in truth for a,b in opp):
                    out['inconsistent']+=1
                    continue
                ref=set(q)<=truth
                learned=select(weights,n,g,s,q)
                out['exact_symbols']+=ref
                if learned.status=='proved':
                    out['proofs']+=1
                    out['verified_replays']+=replay(g,s,q,learned.ordered_rule_indices) and ref
                    out['whole_rules']+=len(s)
                    out['proof_rules']+=len(learned.ordered_rule_indices)
                else:
                    out['unresolved']+=1
    a.out.write_text(json.dumps(dict(source=SOURCE,revision=REF,archive_sha256=SHA,counts=dict(out),
                    weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
                    cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),indent=2)+'\n')
    assert out['proofs']==out['verified_replays']


if __name__=='__main__':
    main()
