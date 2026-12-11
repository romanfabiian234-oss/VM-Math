"""Quantify conservative semantic review of the CLUTRR V394 diagnostic cohort."""
import argparse,json
from collections import Counter
from pathlib import Path
from research_clutrr_edges_v394 import read,mask,proof

# Source row indices, private diagnosis of two unresolved stated-edge warrants.
# 12: adoption does not establish marriage; 14: dancing at an event does not conclusively establish kinship.
UNCERTAIN={12,14}
REVIEWED={0,1,2,3,4,5,6,7,8,9,12,13,14,15,17,18,20,22,24,26,27,29,30,33,34,36,37}
def run(train,test):
    masks={mask(r["story"]) for r in train if r["task_name"]=="task_1.2"}
    rows={}
    for i,r in enumerate(test):
        if r["task_name"]!="task_1.2":continue
        k=mask(r["story"])
        if k in masks:continue
        masks.add(k)
        rows[i]=proof(r)
    if set(rows)!=REVIEWED or any(rows[i] is None for i in rows):
        raise ValueError("review panel does not match source")
    motifs=Counter(tuple(edge[1] for edge in proof_i) for i,proof_i in rows.items() if i not in UNCERTAIN)
    counts={"reviewed":len(rows),"supported_both_edges":len(rows)-len(UNCERTAIN),"uncertain":len(UNCERTAIN),
            "supported_unique_ordered_motifs":len(motifs)}
    return {"counts":counts,"supported_per_motif":{" -> ".join(k):v for k,v in motifs.items()},
            "route":"no_fit", "reason":"Human-derived surface diversity, but too few distinct proof motifs and no source-author grouping."}
def main():
    p=argparse.ArgumentParser()
    for x in ("train","test","out"):p.add_argument("--"+x,required=True)
    p.add_argument("--threads",type=int,choices=[1],default=1);a=p.parse_args()
    x=run(read("train",a.train),read("test",a.test))
    with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()
