"""Validate whether agreement is a useful selective gate on official MathQA dev."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
import time
import numpy as np
import torch

from mathqa_program import Decoder, features, predict, retrieval
from mathqa_verified import compile_program, ingest, numbers, structural_groups, verify


def approved(path):
    train=[]
    dev=[]
    for archive_name,rows in ingest(path):
        if archive_name not in ("train.json","dev.json"):
            raise ValueError("official dev must occur before the test files")
        target=train if archive_name=="train.json" else dev
        for r in rows:
            try:
                item=verify(r)
            except (ValueError,ArithmeticError):
                continue
            target.append((archive_name,item))
        if archive_name=="dev.json":
            break
    return [a for _,a in structural_groups(train)[0]["train"]],[a for _,a in dev]


def execute(program, ns):
    if program is None:
        return None
    try:
        return compile_program(program,ns)
    except (ValueError,ArithmeticError):
        return None


def gates(a,b):
    valid=a is not None and b is not None
    same_number=valid and a[0]==b[0]
    same_code=same_number and a[1]==b[1]
    return {
        "retrieval":None if a is None else a[0],
        "gru":None if b is None else b[0],
        "agree_value":a[0] if same_number else None,
        "agree_program":a[0] if same_code else None,
    }


def result(rows,a,b,indices):
    counts={k:Counter(total=len(indices)) for k in ("retrieval","gru","agree_value","agree_program")}
    types=Counter()
    for i in indices:
        row=rows[i]
        ns=numbers(row.question)
        v,w=execute(a[i],ns),execute(b[i],ns)
        for key,pred in gates(v,w).items():
            counts[key]["abstained" if pred is None else "right" if pred==row.gold else "wrong"]+=1
        if v is not None and w is not None and v[0]==w[0] and v[1]!=w[1]:
            types["same_value_distinct_program"]+=1
            types["distinct_program_wrong_agreement"]+=int(v[0]!=row.gold)
    return {"metrics":counts,"diagnostic":types}


def run(archive,ck):
    start=time.process_time()
    torch.set_num_threads(1)
    train,rows=approved(archive)
    tx,xx=features(train),features(rows)
    idf=np.log((1+len(tx))/(1+(tx>0).sum(0)))+1
    with np.load(ck,allow_pickle=False) as f:
        vocab=tuple(f["vocab"].tolist())
        net=Decoder(len(vocab))
        net.load_state_dict({k:torch.from_numpy(f[k]) for k in net.state_dict()})
    net.eval()
    start_retrieval=time.perf_counter()
    a=retrieval(xx,rows,tx,train,idf)
    retrieve_s=time.perf_counter()-start_retrieval
    start_gru=time.perf_counter()
    b=predict(net,torch.from_numpy((xx/3).astype(np.float32)),rows,vocab)
    gru_s=time.perf_counter()-start_gru
    text_seen={a.normalized for a in train}
    fam_seen={a.family for a in train}
    blind=[i for i,a in enumerate(rows) if a.normalized not in text_seen and a.family not in fam_seen]
    return {"verified_official_dev":result(rows,a,b,list(range(len(rows)))),
            "new_shape_text_official_dev":result(rows,a,b,blind),
            "training_rows":len(train),"retrieval_wall_s":retrieve_s,"gru_wall_s":gru_s,
            "cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.archive,a.checkpoint),indent=2,sort_keys=True)+"\n")
