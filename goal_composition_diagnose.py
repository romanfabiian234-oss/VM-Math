"""Record phase confusions at fixed weights, without retraining the goal router."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from goal_composition import pairs, parse, choose


def run(checkpoint):
    results={}
    with np.load(checkpoint,allow_pickle=False) as ck:
        weights={"factor":(ck["7_factor_w"],ck["7_factor_b"])}
        for name,seed in (("dev",198),("near",471),("far",922)):
            count=Counter()
            for row in pairs(name,seed,180):
                people=parse(row.body)
                for q,t in zip(row.questions,row.phases,strict=True):
                    predicted=choose("factor",q,people,weights)[1]
                    count[f"{t}->{predicted}"]+=1
            results[name]=count
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(a.checkpoint),sort_keys=True,indent=2)+"\n")
