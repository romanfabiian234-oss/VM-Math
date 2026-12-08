"""Independently authored natural-language reciprocal-rate diagnostic."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch

from audit_blind_arithmetic import expression
from audit_blind_arithmetic_scope import gold
from audit_constant_planner_external import evaluate,load_checkpoint
from audit_neural_plan_execution import arithmetic
from audit_typed_quantities import paired,plan_batches
from learned_division_selector import Ranker
from learned_gsm_baseline import Q,UNK,tokens
from learned_trace_planner import MENTIONS,WORDS
from neural_trace_corpus import mentions


def load(a,b,manifest):
    pin=json.loads(manifest.read_text())
    result=[]
    seen=set()
    q_seen=set()
    for path in (a,b):
        blob=path.read_bytes()
        if sha256(blob).hexdigest()!=pin["sources"][path.name]:
            raise ValueError("natural rate shard differs from preregistered bytes")
        pairs=json.loads(blob)
        if not isinstance(pairs,list) or len(pairs)!=pin.get("pairs_per_shard",12):
            raise ValueError("unexpected independent panel size")
        for pair in pairs:
            if pair["id"] in seen or len(pair["variants"])!=2:
                raise ValueError("missing variant or duplicate identity")
            seen.add(pair["id"])
            if pair["id"] in pin["excluded"]:
                continue
            out=[]
            for r,expect in zip(pair["variants"],(2,3),strict=True):
                question=r["question"]
                if question in q_seen or not question.endswith("?"):
                    raise ValueError("duplicate or invalid question")
                q_seen.add(question)
                v,inputs,ops=expression(r["expr"])
                if ops[0]!=expect or len(ops)!=2 or ops[1] not in (0,1) or v!=Fraction(r["answer"]) or v<=0:
                    raise ValueError("wrong independently authored variant")
                observed=[n for _,n in mentions(question,words=True)]
                if any(observed.count(x)!=1 for x in inputs):
                    raise ValueError("a reference number lacks unique provenance")
                path_,answer,_=gold(r["expr"],observed)
                if answer!=v:
                    raise ValueError("inconsistent leg of a reciprocal contrast")
                out.append((question,path_[:2],v,
                            sorted(n for span,n in mentions(question,words=False))))
            if out[0][-1]!=out[1][-1] or out[0][2]==out[1][2] or out[0][1][1][0]!=out[1][1][1][0]:
                raise ValueError("non-matched contrast")
            result.append((pair["id"],out))
    if len(result)<pin.get("minimum_pairs",20) or set(pin["excluded"])-seen or len(result)+len(pin["excluded"])!=len(seen):
        raise ValueError("natural panel is inconsistent after predeclared exclusions")
    return result,pin


def score(net,vocab,records):
    lookup={w:i for i,w in enumerate(vocab)}
    ds=[]
    for _,rows in records:
        for text,path,_,_ in rows:
            x=[Q,*[lookup.get(k,UNK) for k in tokens(text)]]
            positions=[1+len(tokens(text[:span[0]])) for span,_ in mentions(text,words=True)]
            if not 1<=len(positions)<=MENTIONS or len(x)>WORDS:
                raise ValueError("natural text exceeds ordinary limits")
            y=[(op,(a,),(b,)) for op,a,b in path]
            ds.append((x,positions,y))
    exact=[];first=[]
    with torch.no_grad():
        for _,e,_,f,_ in plan_batches(net,ds,False):
            exact.extend(e.tolist())
            first.extend(f.tolist())
    return dict(programs=sum(exact),both_programs=paired(exact),first_operations=sum(first),both_first_operations=paired(first))


def run(a):
    torch.set_num_threads(a.threads)
    start=time.perf_counter()
    records,pin=load(a.a,a.b,a.manifest)
    rows=[dict(question=q,answer=f"#### {g}") for _,u in records for q,_,g,_ in u]
    core=arithmetic(a.arithmetic)
    d=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("wrong arithmetic core")
        d.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    result={};cache={}
    for w in a.weights:
        obj=load_checkpoint(w)
        net,vocab,c=obj
        mode=c.get("typed_surface_arm",c.get("typed_quantity_supervision","baseline"))
        k=f'{c["seed"]}:{mode}'
        if k in result:
            raise ValueError("repeated model")
        z=evaluate(w,rows,core,d,pairs=True,offline=False,with_indices=True,batch_size=64,loaded=obj,arith_cache=cache)
        result[k]=dict(weights_sha256=z["weights_sha256"],answers=z["counters"]["neural"],
                       trace_metrics=score(net,vocab,records))
    return dict(pairs=len(records),rows=len(rows),source_manifest=pin,models=result,elapsed_seconds=time.perf_counter()-start)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("a",type=Path)
    p.add_argument("b",type=Path)
    p.add_argument("manifest",type=Path)
    p.add_argument("weights",nargs="+",type=Path)
    p.add_argument("--threads",type=int,choices=(1,2),default=2)
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    print(json.dumps(run(p.parse_args()),sort_keys=True,indent=2))
