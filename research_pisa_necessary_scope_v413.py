"""Authored counterfactual certificates from two released OECD PISA task roots."""
import argparse, itertools, json
from fractions import Fraction as F
from pathlib import Path

def positive_margins(mean=19):
    # Both are positive integer wins; their average remains the source mean.
    wins=(mean-1,mean+1)
    assert min(wins)>0 and sum(wins)==mean*len(wins) and mean not in wins
    # If there is an added cap at the mean, each nonnegative deficit must be zero
    # whenever the sum of deficits is zero. Enumerate small cases independently.
    for n in (1,2,3):
        candidates=[a for a in itertools.product(range(1,mean+1),repeat=n) if sum(a)==n*mean]
        assert candidates==[(mean,)*n]
    return {"source_plan":"construct_counterexample","source_answer":True,
            "authored_plan":"prove_zero_deficit_for_all","authored_answer":False,
            "quantifier_changed_answer":True}

def forest():
    # Proof for any positive fractions p>q: same areas give one ordering; increasing
    # the area paired with q beyond p/q reverses it. Use dimensionless rational test
    # cases, not a transcript of the source table.
    checks=0
    for i in range(2,100):
        p=F(i,100)
        for j in range(1,i):
            q=F(j,100)
            normal=(p*1,q*1)
            reversed_area=(p*1,q*(p/q+1))
            assert normal[0]>normal[1] and reversed_area[0]<reversed_area[1]
            checks+=1
    return {"source_plan":"show_missing_denominator","source_answer":"not_determined",
            "authored_plan":"equal_denominators_preserve_order","authored_answer":"deducible",
            "rational_cases":checks,"denominator_changed_answer":True}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--stage",choices=["mean","forest","compare"],required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--threads",type=int,choices=[1],default=1)
    p.add_argument("--receipts",nargs="*",default=[]);a=p.parse_args()
    if a.stage=="mean":x={"route":"exact",**positive_margins()}
    elif a.stage=="forest":x={"route":"exact",**forest()}
    else:
        m,f=(json.loads(Path(q).read_text()) for q in a.receipts)
        assert m["quantifier_changed_answer"] and f["denominator_changed_answer"]
        x={"route":"two_roots_no_fit","correct_oracle_pairs":2,"fixed_original_answer_pairs":0,
           "next":"Acquire more independent human-authored roots before evaluating language generalization."}
    with open(a.out,"x",encoding="utf-8") as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=="__main__":main()
