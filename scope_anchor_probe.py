"""Compare words versus boundaries on separately authored holdout wrappers."""
from collections import Counter
import json
import resource
from time import perf_counter
from scope_anchor import TRAIN,TEST,learn,make,predict


def run():
    train=[make(i,TRAIN[i%len(TRAIN)]) for i in range(4400,4640)]
    t=perf_counter()
    models={name:[learn(train,s,flag) for s in (3,33,93)]
            for name,flag in (("flat",False),("boundary",True))}
    train_s=perf_counter()-t
    report={}
    for label,tpl in TEST.items():
        totals=Counter()
        for i in range(77440,77540):
            row=make(i,tpl)
            for group,ws in models.items():
                for k,w in enumerate(ws):
                    p=predict(row,w,group=="boundary")
                    tag=f"{group}_{k}_"
                    totals[tag+"right"]+=p==row[2]
                    totals[tag+"false_assertion"]+=p==1 and row[2]==0
                    totals[tag+"false_refusal"]+=p==0 and row[2]==1
        report[label]=totals
    return {"scores":report,"models":models,"training_s":train_s,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
