"""Frozen holdout of contrasts, including unknown relation semantics."""
from collections import Counter
import json
import resource
from time import perf_counter,process_time
from relation_binder import TRAIN,HELD,contact,example,grammar,induct,literal,pick


def main():
    t,cpu=perf_counter(),process_time()
    train=[example(21000+i,TRAIN[i%len(TRAIN)],i) for i in range(240)]
    models=[induct(train,s) for s in (7,19,53)]
    training=perf_counter()-t
    scores={}
    for fam in (*TRAIN,*HELD):
        outcomes=Counter()
        for i in range(100):
            e=example(i+53000,fam,i)
            preds={"literal":literal(e.sentence),"grammar":grammar(e.sentence)}
            preds.update({f"model{i}":pick(e.sentence,m) for i,m in enumerate(models)})
            for k,p in preds.items():
                result=contact(e,p)
                outcomes[k+"_correct"]+=result==e.expected
                outcomes[k+"_false_numeric"]+=result is not None and result!=e.expected
                outcomes[k+"_refused"]+=result is None
        scores[fam]=outcomes
    print(json.dumps({"scores":scores,"checkpoint":models,"training_s":training,
                      "wall_s":perf_counter()-t,"cpu_s":process_time()-cpu,
                      "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},indent=2))


if __name__=="__main__":
    main()
