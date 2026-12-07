"""Compare held wording risk and certified retain-both baselines."""
from collections import Counter
import json
import resource
from time import perf_counter
from scope_sets import (LABELS,GROUPS,SHIFT,example,train,probabilities,calibrate,
                        prediction,directions)


def rows(start,count,groups):
    return [example(i,groups[i%len(groups)]) for i in range(start,start+count)]


def run():
    train_set=rows(31200,360,GROUPS)
    cal=rows(39000,180,GROUPS)
    test={"same-surface":rows(11810,360,GROUPS),
          "held-wording":rows(62600,450,SHIFT)}
    results={}
    checkpoints={}
    started=perf_counter()
    training=0.
    for suffix in ("bag","boundary"):
        for seed in (17,77,119):
            t0=perf_counter()
            m=train(train_set,suffix,seed)
            training+=perf_counter()-t0
            q=calibrate(cal,m,.1)
            by=calibrate(cal,m,.1,True)
            tag=f"{suffix}/{seed}"
            checkpoints[tag]={"weights":m,"global":q,"per_label":by}
            for group,examples in test.items():
                scores=Counter()
                for r in examples:
                    gold=r[2]
                    probs=probabilities(r,m)
                    sets={"argmax":(LABELS[int(probs.argmax())],),"global":prediction(probs,q),
                          "per_label":prediction(probs,by),"retain_everything":LABELS}
                    for h,bank in sets.items():
                        scores[h+"_label_covered"]+=gold in bank
                        scores[h+"_label_set_size"]+=len(bank)
                        truth=directions((gold,))
                        predicted=directions(bank)
                        scores[h+"_exact_correct"]+=len(truth)==1 and truth==predicted
                        scores[h+"_false_exact"]+=len(predicted)==1 and truth!=predicted
                        scores[h+"_semantic_missed"]+=not truth<=predicted
                        scores[h+"_empty"]+=not predicted
                results[f"{tag}/{group}"]=scores
    return {"metrics":results,"models":checkpoints,"training_seconds":training,
            "wall_s":perf_counter()-started,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
