"""Localize source-vs-abstention error on generated dev, without held data."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from train_neural_event_edge_linker import load_linker,score_row
from train_value_support_verifier import atom


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    data=args.data.read_bytes()
    rows=json.loads(data)
    if rows.get("split")!="dev":
        raise ValueError("development audit requires the separately generated dev source")
    model,meta=load_linker(args.weights)
    if sha256(data).hexdigest()==meta["data_sha256"] or rows["seed"]!=meta["seed"]:
        raise ValueError("wrong seed or reused training source")
    # No threshold changes or scores go back to the model.
    counts=defaultdict(Counter)
    pairs=defaultdict(list)
    for row in rows["rows"]:
        r=score_row(model,row)
        y=row["gold_edge"]
        prediction=r["prediction"]
        flat=sorted(r["scores"],key=lambda z:-z["score"])
        keys=[[x["event_id"],x["quantity_id"]] for x in flat]
        n=key_index(keys,y)
        supported=y is not None
        margin=flat[0]["score"]-r["none_score"] if flat else 0.
        event_ok=bool(supported and keys[0][0]==y[0])
        quant_ok=bool(supported and keys[0][1]==y[1])
        unit=dict(rows=1,supported=supported,exact=prediction==y,
                  top_1=n==1,top_3=0<n<=3,same_event=event_ok,same_mention=quant_ok,
                  false_refused=supported and prediction is None,
                  false_accepted=not supported and prediction is not None,
                  positive_margin_sum=margin if supported else 0.,
                  negative_margin_sum=margin if not supported else 0.)
        for g in ("total",row["family"]):
            counts[g].update(unit)
        if not supported:
            counts["null:"+row["null_reason"]].update(unit)
        pairs[row["pair"]].append(prediction==y)
    atom(args.out,dict(coverage=counts,config=meta,results=dict(all_trios=sum(all(h) and len(h)==3 for h in pairs.values()),parents=len(pairs)),
                       dev_sha256=sha256(data).hexdigest(),cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))


def key_index(xs,y):
    return xs.index(y)+1 if y is not None and y in xs else -1


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","weights","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--threads",default=1,choices=(1,),type=int)
    run(p.parse_args())
