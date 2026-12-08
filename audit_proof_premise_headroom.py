"""Measure headroom for learned proof-premise priority, offline and training-only."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter,process_time

from proof_agenda import agenda
from proof_witness import replay


def panel(seed):
    rng=Random(seed)
    rows=[]
    for i in range(36):
        depth=5+i%4;decoys=18+5*(i%5);kind=("positive","unknown","contrast")[i%3]
        labels=iter(rng.sample(range(1,4000),600))
        nodes=[next(labels) for _ in range(depth+1)]
        guards=[next(labels) for _ in range(depth)]
        facts={nodes[0],*guards}
        if kind=="unknown":facts.remove(guards[depth//2])
        rules=[(nodes[j],guards[j],nodes[j+1]) for j in range(depth)]
        # A matching conclusion does not imply the right binding can fire.
        for j in range(decoys):
            a,b=next(labels),next(labels)
            present=j%2==0
            if present:facts.add(a)
            rules.append((a,b,nodes[1+j%depth]))
            if j%3==0:rules.extend([(a,None,b),(b,None,a)]) if not present else rules.extend([(b,None,a),(b,None,b)])
            if j%4==0:
                c,d=next(labels),next(labels)
                facts.add(c)
                rules.append((c,None,d))
        if kind=="contrast":
            # Explicit negative query goal with its own path. No conflict
            # made by interpreting unknown as false.
            target=-nodes[-1]
            rules.append((nodes[-2],guards[-1],target))
        else:target=nodes[-1]
        rng.shuffle(rules)
        rows.append(dict(id=f"proof-train-{seed}-{i:02}",kind=kind,facts=sorted(facts),
                         rules=rules,goal=target,offline_witness_min=depth))
    return rows


def naive(facts,rules,goal):
    state=set(facts)
    for i in range(len(rules)+1):
        nxt=state|{c for a,b,c in rules if a in state and (b is None or b in state)}
        if nxt==state:return goal in nxt
        state=nxt
    raise ValueError("invalid closure extent")


def relevant(facts,rules,goal):
    by_head=defaultdict(list)
    for j,(_,_,c) in enumerate(rules):by_head[c].append(j)
    todo=[goal];seen=set(facts);ix=set()
    while todo:
        t=todo.pop()
        if t in seen:continue
        seen.add(t)
        for k in by_head[t]:
            ix.add(k)
            a,b,_=rules[k]
            todo.append(a)
            if b is not None:todo.append(b)
    ids=sorted(ix)
    d=agenda(facts,[rules[i] for i in ids],[goal])
    w=tuple(ids[t] for t in d.ordered_rule_indices)
    return d.status,w,d.visited,len(ids)


def run(seed,out):
    cpu=process_time()
    rows=panel(seed)
    h=sha256(json.dumps(rows,separators=(",",":"),sort_keys=True).encode()).hexdigest()
    totals=defaultdict(Counter);details=[]
    for row in rows:
        g=row["goal"];known=row["facts"];r=row["rules"];kind=row["kind"]
        gold=naive(known,r,g)
        if gold!=(kind!="unknown"):raise ValueError("unexpected generated proof topology")
        methods={}
        for m in ("forward","ancestry_first"):
            t=perf_counter()
            if m=="forward":
                z=agenda(known,r,[g]);status,w,n,k=z.status,z.ordered_rule_indices,z.visited,0
            else:status,w,n,k=relevant(known,r,g)
            s=perf_counter()-t
            accepted=status=="proved"
            if accepted and not replay(known,r,[g],w):raise ValueError("failed replay")
            if accepted!=gold:raise ValueError("closure mismatch")
            tally=dict(rows=1,correct=1,proved=int(accepted), indexed_rules=len(r),
                       activations=n,reverse_edges=k,witness_rules=len(w),wall_seconds=s)
            totals[m].update(tally)
            methods[m]=tally
        details.append(dict(id=row["id"],case=kind,methods=methods,
                            offline_witness_min=row["offline_witness_min"]))
    # A training signal is not automatically a practical speed gain. The next
    # pilot must show reduction in total time over the strongest exact baseline.
    out.parent.mkdir(parents=True,exist_ok=True)
    p=out.with_suffix(".tmp")
    p.write_text(json.dumps(dict(seed=seed,data_sha256=h,results=totals,details=details,
                    cpu_seconds=process_time()-cpu),indent=2,allow_nan=False)+"\n")
    p.replace(out)
    print(json.dumps(totals))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    run(a.seed,a.out)
