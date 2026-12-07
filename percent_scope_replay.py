"""Independent lexical replay: base mention, decoy, negation, and unknown syntax."""
from collections import Counter
import json
from random import Random
from time import process_time
from percent_scope import base
from percent_scope_probe import gate,utter


def run():
    pairs={
        "anchored":[("the base is the original level","initial"),
                    ("the base is the current level","current")],
        "unknown":[("it was figured on day-one holdings","either"),
                   ("it was taken from the amount just before this change","either")],
        "quoted":[('a note quotes "the base is the original level" without verifying it',"either"),
                  ('a note quotes "the base is the current level" without verifying it',"either")],
        "negation":[("it is not true that the base is the original level","either"),
                    ("it is not true that the base is the current level","either")],
        "extra_stage":[("the base is the original level, then another 5 percent was added","either"),
                       ("the base is the current level, then another 5 percent was added","either")],
    }
    rng=Random(513589)
    start=process_time()
    bank={}
    for name,rows in pairs.items():
        d={m:Counter() for m in ("whole_suffix","stage_only")}
        for i in range(90):
            text,y=rows[i%2]
            s=utter(text,i,rng.randrange(1,49))
            for method,f in (("whole_suffix",gate),("stage_only",base)):
                predicted=f(s)
                d[method]["correct" if predicted==y else
                    "missed_affirmation" if predicted=="either" else "false_assertion"]+=1
        bank[name]=d
    return dict(seed=513589,cases=450,groups=bank,cpu_seconds=process_time()-start)


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
