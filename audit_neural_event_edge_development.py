"""Localize source-vs-abstention error on generated dev, without held data."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
import re
from pathlib import Path
from time import perf_counter,process_time

import torch

from train_neural_event_edge_linker import load_linker,score_row
from train_value_support_verifier import atom


def renamed_story(row):
    """Stress stable identity only; mechanically preserve roles and candidate IDs."""
    from vm_neural_event_edge_training_data import DEV_NAMES,TIMES
    names=tuple(DEV_NAMES)+tuple(TIMES)
    change={x:"Zel"+("av","om","nira","thon")[i%4]+chr(65+i%26)+chr(97+i//26)
            for i,x in enumerate(names)}
    pat=re.compile(r"\b(?:"+"|".join(map(re.escape,names))+r")\b")
    text=row["story"]
    def offset(at):
        return at+sum(len(change[m[0]])-len(m[0]) for m in pat.finditer(text) if m.end()<=at)
    def spans(z):
        return [{**r,"start":offset(r["start"]),"end":offset(r["end"])} for r in z]
    return {**row,"story":pat.sub(lambda m:change[m[0]],text),
            "query":pat.sub(lambda m:change[m[0]],row["query"]),
            "events":spans(row["events"]),"quantities":spans(row["quantities"])}


def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    wall,cpu=perf_counter(),process_time()
    data=args.data.read_bytes()
    rows=json.loads(data)
    if rows.get("split")!="dev":
        raise ValueError("development audit requires the separately generated dev source")
    if args.word_align:
        from train_neural_event_word_alignment import load_linker as load_words,score_row as score_words
        model,meta=load_words(args.weights)
        scorer=lambda r:score_words(model,r,meta["arm"])
    else:
        model,meta=load_linker(args.weights)
        scorer=lambda r:score_row(model,r)
    if sha256(data).hexdigest()==meta["data_sha256"] or rows["seed"]!=meta["seed"]:
        raise ValueError("wrong seed or reused training source")
    # No threshold changes or scores go back to the model.
    counts=defaultdict(Counter)
    pairs=defaultdict(list);swaps=defaultdict(list)
    for raw in rows["rows"]:
        row=renamed_story(raw) if args.renamed else raw
        r=scorer(row)
        y=row["gold_edge"]
        prediction=r["prediction"]
        flat=sorted(r["scores"],key=lambda z:-z["score"])
        keys=[[x["event_id"],x["quantity_id"]] for x in flat]
        n=key_index(keys,y)
        supported=y is not None
        margin=flat[0]["score"]-r["none_score"] if flat else 0.
        event_ok=bool(supported and keys[0][0]==y[0])
        quant_ok=bool(supported and keys[0][1]==y[1])
        elig_event=[v for v in keys if supported and v[0]==y[0]]
        elig_quantity=[v for v in keys if supported and v[1]==y[1]]
        unit=dict(rows=1,supported=supported,exact=prediction==y,
                  top_1=n==1,top_3=0<n<=3,same_event=event_ok,same_mention=quant_ok,
                  exact_with_event=bool(len(elig_event)>=2 and elig_event[0]==y),
                  event_oracle_eligible=len(elig_event)>=2,
                  exact_with_quantity=bool(len(elig_quantity)>=2 and elig_quantity[0]==y),
                  quantity_oracle_eligible=len(elig_quantity)>=2,
                  false_refused=supported and prediction is None,
                  false_accepted=not supported and prediction is not None,
                  positive_margin_sum=margin if supported else 0.,
                  negative_margin_sum=margin if not supported else 0.)
        for g in ("total",row["family"]):
            counts[g].update(unit)
        if not supported:
            counts["null:"+row["null_reason"]].update(unit)
        pairs[row["pair"]].append(prediction==y)
        if supported:swaps[row["pair"]].append(n==1)
    atom(args.out,dict(coverage=counts,config=meta,results=dict(all_trios=sum(all(h) and len(h)==3 for h in pairs.values()),parents=len(pairs),
                      forced_source_pairs=sum(all(h) and len(h)==2 for h in swaps.values()),renamed=args.renamed),
                       dev_sha256=sha256(data).hexdigest(),cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall))


def key_index(xs,y):
    return xs.index(y)+1 if y is not None and y in xs else -1


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","weights","out"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--word-align",action="store_true")
    p.add_argument("--renamed",action="store_true")
    p.add_argument("--threads",default=1,choices=(1,),type=int)
    run(p.parse_args())
