"""Frozen contract diagnostic: same mathematics, counterfactual output requests."""
import argparse
import collections
import itertools
import random
from pathlib import Path

from experiment_queue import atomic
from research_polygon_goal_binding_v659 import broad,expected,scoped

# Authored after core freeze; three families are intentionally outside its original phrasing.
CHALLENGE={
 "contrasting_utterance":dict(
    pair="How many ordered pairs qualify? The total highlighted in the worksheet was a different answer.",
    orbit="We wrote the ordered pairs in the margin. How many unordered pairs remain?",
    x="Let g be the ordered pairs and let h be the possible x values. How many values of x occur at least once?",
    y="Counting ordered pairs answers an earlier question. How many possible y values are represented?",
    sum="The list is made of ordered pairs. How many distinct sums can those produce?",
    diff="Our earlier count used distinct sums. How many distinct differences are possible?"),
 "reference_switch":dict(
    pair="Let a be the ordered pairs. Let b denote possible totals. What is the cardinality of set a?",
    orbit="Let f denote the unordered pairs. Let g be the ordered pairs. What is the number of elements in set f?",
    x="Let d stand for first coordinates that actually occur. How large is d?",
    y="Call the collection of all second coordinates S. How many elements does that collection contain?",
    sum="Considering the numerical totals alone, give the size of the collection they make.",
    diff="By differences I mean subtracting the second entry from the first. What is the size of the resulting set?"),
 "same_kind_proof_separation":dict(
    pair="How many ordered pairs fit? Also prove completeness.",
    orbit="How many unordered pairs qualify? Include justification.",
    x="How many first coordinates show up? Explain why the count is exact.",
    y="How many second coordinates show up? Give a convincing derivation.",
    sum="Count distinct sums. Show why no sum is left out.",
    diff="Count distinct differences. Supply a proof, not just a number."),
 "overloaded_clauses":dict(
    pair="Instead of counting possible x values, how many assignments to both variables work?",
    orbit="Count the pairs, with reversed order identified.",
    x="For each y you can enumerate all pairs. I only need the count of attained first coordinates.",
    y="How many different values does the variable y actually take?",
    sum="What is the number of outcomes for x plus y rather than for the full pair?",
    diff="First consider all ordered pairs, then tell me how many different values x minus y gives."),
}
CLARIFY=[
 "How many can we get?",
 "There are ordered pairs and possible x values. Count them.",
 "How many ordered pairs and unordered pairs are there?",
 "List all possible totals, then exhibit a witness.",
 "Give two distinct differences rather than their number.",
 "We use set a for first coordinates. We use set a for second coordinates. Count the members of set a."
]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    r=random.Random(589264)
    roots=[]
    for _ in range(1200):
        n=r.randint(4,12)
        B=(0,n,0,r.randint(3,11))
        rows=[(r.randint(0,9),r.randint(0,9),r.randint(0,8),r.randint(2,11)) for _ in range(r.randrange(2))]
        hs=[(r.randint(-4,4),r.randint(-4,4),r.randint(-2,18)) for _ in range(r.randint(1,3))]
        F={(x,y) for x,y in itertools.product(range(B[1]+1),range(B[3]+1))
           if all((a*x+b*y-c)%m==0 for a,b,c,m in rows) and all(a*x+b*y<=c for a,b,c in hs)}
        truth={"pair":len(F),"orbit":len({tuple(sorted((x,y))) for x,y in F}),
            "x":len({x for x,y in F}),"y":len({y for x,y in F}),
            "sum":len({x+y for x,y in F}),"diff":len({x-y for x,y in F})}
        if len(set(truth.values()))>=4:
            oracle=expected(rows,B,hs)
            assert oracle==truth
            roots.append(truth)
    if len(roots)<190:
        raise AssertionError("insufficient discriminating independently verified roots")
    stats=collections.defaultdict(collections.Counter)
    for fam,tests in CHALLENGE.items():
        for role,txt in tests.items():
            gold=(role,fam=="same_kind_proof_separation")
            for name,router in [("scoped",scoped),("global",broad)]:
                got=router(txt)
                s=stats[(fam,name)]
                s["directives"]+=1
                s["exact_roles_and_flags"]+=got==gold
                s["abstentions"]+=got[0] is None
                for z in roots:
                    s["exact_goal_and_numeric"]+=got==gold and z.get(got[0])==z[role]
                    s["accidental_numeric_only"]+=got!=gold and z.get(got[0])==z[role]
        for name in ("scoped","global"):
            stats[(fam,name)]["joint_rows"]=len(roots)*len(tests)
    safe={}
    for name,router in [("scoped",scoped),("global",broad)]:
        safe[name]=sum(router(t)[0] is None for t in CLARIFY)
    atomic(args.out,dict(route="exact_value_lookups_not_numeric_reasoning_frozen_routing",
        distinct_mathematical_roots=len(roots),unique_text_requests=sum(len(v) for v in CHALLENGE.values()),
        ambiguous_or_unsupported=len(CLARIFY),safe_abstentions=safe,
        stats={".".join(k):dict(v) for k,v in stats.items()}))
if __name__=="__main__":
    main()
