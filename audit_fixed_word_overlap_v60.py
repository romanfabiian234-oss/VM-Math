"""Fixed candidate lexical-overlap diagnostic, no fitting or deployment."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_final_action_clause_v58 import PANEL_SHA
from experiment_queue import atomic
from neural_transfer_story import tokenize

STOP=frozenset(("a an and any are as at be been by could did do does for from had has have how if in is it its many much of on or should that the their them then there they this to was were what when which who will with would".split()))
RADIUS=4


def visible_scores(prompt):
    words,indices,groups,q,*_=tokenize(prompt)
    if not isinstance(q,int):raise ValueError("unexpected question boundary")
    def tokens(ids):
        return {words[j] for j in ids if words[j].isascii() and words[j].isalpha() and words[j] not in STOP}
    question=tokens(range(q,len(words)))
    candidates=[]
    for p in indices:
        clause=tokens(i for i in range(max(0,p-RADIUS),min(len(words),p+RADIUS+1)) if groups[i]==groups[p] and i<q)
        candidates.append((len(clause&question),Fraction(len(clause&question),max(1,len(clause|question)))))
    result={}
    for mode,values in (("overlap",[v[0] for v in candidates]),("jaccard",[v[1] for v in candidates])):
        best=max(values,default=0)
        ties=[i for i,x in enumerate(values) if x==best]
        result[mode]=(best,ties)
    return result


def score(rows,paired):
    # Accept ties only as abstentions; no target or prefix before all raw scores.
    predicted=[visible_scores(r["prompt"]) for r in rows]
    totals=defaultdict(Counter);families=defaultdict(list)
    for r,by in zip(rows,predicted,strict=True):
        i=r["final_number_index"]
        for mode,(v,g) in by.items():
            ptr=g[0] if len(g)==1 and v>0 else None
            stats=dict(rows=1,correct=ptr==i,nonabstain=ptr is not None,any_overlap=v>0,
                gold_among_positive_maxima=v>0 and i in g,positive_tie=v>0 and len(g)>1)
            totals[mode].update(stats)
            if paired:families[mode,r["pair_id"]].append((i,ptr))
    for (mode,_),pair in families.items():
        if len(pair)!=2 or pair[0][0]==pair[1][0]:raise ValueError("wrong twin goal")
        totals[mode+":pair"].update(rows=1,both_correct=all(t==p for t,p in pair),
             both_nonabstain=all(p is not None for t,p in pair),switched=pair[0][1]!=pair[1][1])
    return totals


def run(a):
    c,w=process_time(),perf_counter()
    d=a.fixture.read_bytes()
    if sha256(d).hexdigest()!=PANEL_SHA:raise ValueError("incorrect V58 panel seal")
    rows=json.loads(d)["items"]
    from vm_final_action_svamp_v55 import cohort
    other,scope=cohort()
    if len(rows)!=40 or len(other)!=89:raise ValueError("incorrect comparison inventory")
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results={"v58_twins":score(rows,True),"released_svamp":score(other,False)},
        fixture_sha256=PANEL_SHA,external_sha256={k:v for k,v in scope.items() if "sha256" in k},
        method="fixed +/-4 same-sentence physical numeral context; raw bag overlap or Jaccard across final question; no prefix or fit; ties abstain",
        cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
