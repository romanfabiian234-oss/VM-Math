"""Held-out authored paired transactions: local balance cannot certify the whole story."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
import json
import resource
from time import perf_counter
from narrative_ground import query,strict
from narrative_joint_ledger import execute,check_arithmetic


def run():
    counts=Counter()
    t=perf_counter()
    for s in range(12060,12220):
        r=Random(s)
        donor,receiver,other=r.sample(("arjun","daria","sana","ellis"),3)
        first,second,third=(r.randrange(8,31) for _ in range(3))
        giv=min(first,second)-1
        for d in ("money","mass","count"):
            a,b,ratio={"money":("dollars","cents",100),"mass":("kilograms","grams",1000),
                       "count":("boxes","boxes",1)}[d]
            for switch in ("normal","poor-sender","poor-unrelated","swapped","missing-actor"):
                head=[f"{donor} started with {first} {a}",f"{receiver} started with {second} {a}",
                      f"{other} started with {third} {a}"]
                amount=giv
                q=f"What is the final amount for {receiver} in {b}?"
                cond=Q(second*ratio+giv)
                if switch=="normal":
                    tail=[f"{donor} gave {receiver} {giv} {b}"]
                elif switch=="swapped":
                    tail=[f"{giv} {b} went from {receiver} to {donor}"]
                    cond=Q(second*ratio-giv)
                elif switch=="missing-actor":
                    head.pop(0)
                    tail=[f"{donor} gave {receiver} {giv} {b}"]
                elif switch=="poor-sender":
                    amount=first*ratio+1
                    tail=[f"{donor} gave {receiver} {amount} {b}"]
                else:
                    tail=[f"{donor} gave {receiver} {giv} {b}",
                          f"{other} removed {third*ratio+1} {b}"]
                story=". ".join(head+tail)+"."
                got=execute(story,q)
                want=("proved" if switch in ("normal","swapped") else
                      "unsupported" if switch=="missing-actor" else "inconsistent")
                assert got.status==want
                if want=="proved":
                    assert got.amount==cond
                if want!="unsupported":
                    who,(dim,scale)=query(q)
                    assert check_arithmetic(got.trace,got,who,scale)
                counts[want]+=1
                if want!="proved" and strict(story,q) is not None:
                    counts["local_wrong_number"]+=1
    return {"counts":counts,"wall_s":perf_counter()-t,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
