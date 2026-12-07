"""Offline abstention analysis; no inference defaults are changed."""
import argparse
import json
from pathlib import Path

import numpy as np

from challenge import PANEL
from tasks import panel, oracle
from vmmath import OPS, execute, features, load_model, parse, predict

WEIGHTS = ("recurrent.npz","v0-d3-seed23.npz","v0-d3-seed47.npz")
THRESHOLDS = (0., .65,.80,.9,.98,.995)


def rows(model, examples):
    for question, gold in examples:
        try:
            start, clauses=parse(question)
        except ValueError:
            yield {"valid":False,"correct":False,"confidence":0.,"agreement":False}
            continue
        x=np.stack([features(s) for s,_ in clauses])
        predictions=[predict(p,x,meta["depth"]) for p,meta in model]
        pred, conf, _=predictions[0]
        agree=all(np.array_equal(pred,x[0]) for x in predictions[1:])
        try:
            answer=str(execute(start,[(OPS[i],c[1]) for i,c in zip(pred,clauses)]))
        except ZeroDivisionError:
            yield {"valid":False,"correct":False,"confidence":0.,"agreement":False}
            continue
        yield {"valid":True,"correct":answer==gold,"confidence":float(conf.min()),"agreement":agree}


def summarize(data, t, consensus):
    admitted=[row for row in data if row["valid"] and row["confidence"]>=t
              and (not consensus or row["agreement"])]
    return {"n":len(data),"returned":len(admitted),"correct":sum(row["correct"] for row in admitted)}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out",type=Path,default=Path("reports/selective.json"))
    args=ap.parse_args()
    m=[load_model(Path("checkpoints")/w) for w in WEIGHTS]
    sets={s:[(x.prompt,x.answer) for x in panel(s)] for s in ("calibration","new_phrasing","compositional")}
    sets["challenge"]=[(q,str(oracle(int(q.split(";")[0].split()[-1]),y,z))) for q,y,z in PANEL]
    d={k:list(rows(m,v)) for k,v in sets.items()}
    c=d["calibration"]
    candidates=[]
    for use_consensus in (False,True):
        for t in THRESHOLDS:
            val=summarize(c,t,use_consensus)
            # Minimum calibration coverage 80%; maximize precision, then coverage,
            # then prefer a single model over three when tied.
            if val["returned"]>=.8*val["n"]:
                candidates.append((val["correct"]/val["returned"],val["returned"],
                                   int(not use_consensus),-t,t,use_consensus))
    if candidates:
        *_,chosen,consensus=max(candidates)
        locked={k:summarize(v,chosen,consensus) for k,v in d.items()}
    else:
        chosen=consensus=locked=None
    result={"selected_threshold":chosen,"selected_consensus":consensus,"locked_policy":locked,
            "always_answer_when_valid":{k:summarize(v,0,False) for k,v in d.items()},
            "diagnostics_not_used_for_selection":{
                k:{name:summarize(v,t,agree) for name,t,agree in
                   [("confidence90",.9,False),("all_seed_agree",0,True),("both",.9,True)]}
                for k,v in d.items()}}
    args.out.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__": main()
