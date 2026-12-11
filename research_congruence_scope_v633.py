"""Strict output-contract audit of independently authored number-theory goals.
No source prose is stored or learned. Manually supplied semantic plans.
"""
import argparse
import collections
import math
from pathlib import Path

from experiment_queue import atomic
from research_congruence_projection_v630 import intersect


def scalar(pairs):
    return [(a,0,c,m) for a,c,m in pairs]


def exact_solutions(pairs):
    M=math.lcm(*(m for a,c,m in pairs))
    pts=[x for x in range(M) if all((a*x-c)%m==0 for a,c,m in pairs)]
    return M,pts


def certify_scalar(pairs,kind,bound=None):
    L=intersect(scalar(pairs))
    if L is None:
        return {"exists":False} if kind=="exists" else {"kind":"empty"}
    r,p,_,_,_=L
    if kind=="exists":
        return {"exists":True}
    if kind=="one":
        return {"witness":r}
    if kind=="positive_min":
        return {"min":r or p,"lower":1}
    if kind=="class":
        return {"class":[r,p]}
    if kind=="residue_count":
        if bound is None or bound%p:
            return {"kind":"undefined_quotient_scope"}
        return {"count":bound//p,"quotient":bound}
    if kind=="bounded_all":
        return {"members":list(range(bound[0]+(r-bound[0])%p,bound[1]+1)) if p==1
                              else list(range(bound[0]+(r-bound[0])%p,bound[1]+1,p)),
                "bounds":list(bound)}
    raise ValueError(kind)


def expected(pairs,kind,bound):
    M,pts=exact_solutions(pairs)
    if not pts:
        return {"exists":False} if kind=="exists" else {"kind":"empty"}
    if kind=="exists":
        return {"exists":True}
    if kind=="one":
        return {"witness":pts[0]}
    if kind=="positive_min":
        return {"min":next(x for x in range(1,M+1) if x%M in pts),"lower":1}
    p=next(k for k in range(1,M+1) if {((x+k)%M) for x in pts}==set(pts))
    if kind=="class":
        return {"class":[pts[0],p]}
    if kind=="residue_count":
        if bound%p:
            return {"kind":"undefined_quotient_scope"}
        return {"count":sum(x%M in pts for x in range(bound)),"quotient":bound}
    if kind=="bounded_all":
        return {"members":[x for x in range(bound[0],bound[1]+1) if x%M in pts],
                "bounds":list(bound)}
    raise ValueError(kind)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--threads",type=int,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    # These are numeric abstractions of selected portions, not verbatim prompts or a fit corpus.
    external=[
        ("mit","class",[(35,14,28)],None),
        ("mit","residue_count",[(35,14,28)],28),
        ("mit","exists",[(1,3,8),(1,1,12)],None),
        ("western","bounded_all",[(3,2,11),(4,6,7)],(0,76)),
        ("western","bounded_all",[(4,11,13),(2,7,17)],(0,220)),
        ("western","bounded_all",[(1,3,7),(1,6,13)],(0,90)),
        ("berkeley","positive_min",[(1,3,4),(1,2,3)],None),
        ("gordon","class",[(6,3,9)],None),
        ("gordon","one",[(1,9,10),(1,9,11),(1,0,13)],None),
        ("gordon","positive_min",[(1,i-1,i) for i in range(2,7)]+[(1,0,7)],None),
        ("gordon","class",[(1,4,6),(1,7,15)],None),
    ]
    original=[
        ("original","positive_min",[(1,0,4),(1,0,6)],None),
        ("original","bounded_all",[(1,2,4)],(-10,15)),
        ("original","residue_count",[(6,3,9)],3),
        ("original","residue_count",[(6,3,9)],9),
        ("original","residue_count",[(6,3,9)],4),
        ("original","bounded_all",[(1,1,2)],(0,0)),
        ("original","bounded_all",[],(-2,2)),
        ("original","exists",[(1,0,17)],None),
    ]
    stats=collections.defaultdict(collections.Counter)
    for source,kind,pairs,bound in external+original:
        assert certify_scalar(pairs,kind,bound)==expected(pairs,kind,bound)
        stats[source]["execution_with_given_plan"]+=1
        baseline=certify_scalar(pairs,"one")
        stats[source]["fixed_one_witness_type_correct"]+=baseline==expected(pairs,kind,bound)
    # Historical rice problem, standard exact-multiple reading of container sizes.
    # Without a minimality/bound premise, the answer is an infinite affine family.
    rice=[(1,1,19),(1,14,17),(1,1,12)]
    M,pts=exact_solutions(rice)
    assert len(pts)==1 and M>0
    z=pts[0]
    cert=certify_scalar(rice,"class")
    assert cert=={"class":[z,M]} and z>14
    witnesses=[[v-1,v-14,v-1,sum((v-1,v-14,v-1))] for v in (z,z+M)]
    assert witnesses[0]!=witnesses[1]
    assert all(w[0]%19==w[1]%17==w[2]%12==0 for w in witnesses)
    atomic(args.out,dict(route="manual_public_goal_transcription_not_language_test",
         checked={k:dict(v) for k,v in stats.items()},
         selected_out_of_scope={"berkeley_intermediate_crt_inverse_trace":1,
                                "gordon_construct_congruences_with_changed_moduli":1,
                                "gordon_general_symbolic_proof_count":1},
         rice_historical_root_underdetermined_without_least_positive_or_upper_bound=True))
if __name__=="__main__":
    main()
