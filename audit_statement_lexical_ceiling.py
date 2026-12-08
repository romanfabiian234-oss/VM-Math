"""Diagnostic label collisions after entity/numeric masking and word vocabulary."""
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import argparse

from learned_statement_bind import tokenize
from train_statement_compose import held,vocabulary


def audit(rows,v):
    buckets=defaultdict(lambda:defaultdict(Counter))
    measure=defaultdict(Counter)
    for group,names,a,b,_ in rows:
        for x in (a,b):
            raw,label,roles,goal=x
            t,_,pos=tokenize(raw,names,v)
            k=tuple(t)
            c=measure[group]
            c["statements"]+=1;c["tokens"]+=int((t!=0).sum())
            c["unknown_tokens"]+=int((t==1).sum());c["statements_with_unknown"]+=int((t==1).any())
            buckets[group][k][(label,tuple(roles),tuple(pos))]+=1
    for g,b in buckets.items():
        c=measure[g]
        c["distinct_input_signatures"]=len(b)
        c["ambiguous_signatures"]=sum(len(q)>1 for q in b.values())
        c["statements_in_ambiguous_signatures"]=sum(sum(q.values()) for q in b.values() if len(q)>1)
        c["deterministic_statement_ceiling"]=sum(max(q.values()) for q in b.values())
    return dict(groups=measure,n_systems=len(rows),vocab_sha256=sha256(json.dumps(v,sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    v=audit(held(),vocabulary())
    tmp=a.output.with_suffix(".tmp");tmp.write_text(json.dumps(v,indent=2)+"\n");tmp.replace(a.output)
    print(json.dumps(v,indent=2))
