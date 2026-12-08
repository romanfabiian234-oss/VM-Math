"""Matched training-only relation counterfactuals; held stories are separate."""
from fractions import Fraction as Q
from random import Random

from vm_inverse_language_training_data import NOUNS


def cases():
    rng=Random(11470591)
    rows=[]
    for j in range(120):
        n=NOUNS[j%len(NOUNS)]
        t=("minutes","seconds","hours","days")[(j//3)%4]
        tick=t[:-1]
        a,b,c=rng.sample(range(2,27),3)
        u,v=rng.sample(("blue","mint","amber","jade","ivory","umber","violet","gray"),2)
        p=f"{a} {n} per {tick}"; q=f"{b} {n} per {tick}"
        a0=f"{a} {t}"; b0=f"{b} {t}"; c0=f"{c} {t}"
        branch=j%3
        choose_target_first=(j//3)%2==0
        target=u if choose_target_first else v
        other=v if choose_target_first else u
        if branch==0:
            fam="rate_time";q0=f"How many {n} did the {target} line produce"
            statements=[f"The {target} line runs at {p}",f"The {other} line is logged separately",
                        f"The {{source}} line ran for {b0}",
                        "The unused packing sheets do not describe this work"]
            slots={"rate":p,"time":b0};eq=f"{a}*{b}=x";y=Q(a*b)
        elif branch==1:
            fam="equal_output";q0=f"How many {n} per {tick} did the {target} line produce"
            statements=[f"The {other} line ran for {b0} at {p}",f"The {target} line ran for {c0}",
                        "Both lines processed batches of the same {source}",
                        "No color information is needed for the output count"]
            slots={"rate":p,"known_time":b0,"other_time":c0};eq=f"{a}*{b}=x*{c}";y=Q(a*b,c)
        else:
            fam="parallel_rates";q0=f"How many {n} did the two lines produce together"
            statements=[f"The {u} line puts out {p}",f"The {v} line puts out {q}",
                        f"The {c0} entry in the log describes the {{source}}",
                        "The joint run had no planned break"]
            slots={"rate_a":p,"rate_b":q,"time":c0};eq=f"x=({a}+{b})*{c}";y=Q((a+b)*c)
        source=(target,other) if branch==0 else ("size","color") if branch==1 else ("joint run","safety inspection")
        rng.shuffle(statements)
        parent=f"paired-lang-train-{j:04}"
        for i in (0,1):
            text=". ".join(x.format(source=source[i]) for x in statements)+". "+q0+"?"
            good=i==0
            row=dict(id=f"{parent}-{i}",parent=parent,family=fam if good else "control",
              text=text,roles=list(slots.values()),equation=eq if good else None,answer=str(y) if good else None,
              status="unique" if good else "refused",reason=None if good else "counterfact_no_target_relation")
            if good:row["slots"]=slots
            rows.append(row)
    return rows
