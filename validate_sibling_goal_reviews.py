"""Validate independently solved sibling drills against sealed human train provenance."""
import argparse
import ast
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path

from audit_blind_arithmetic import OPS,expression
from neural_trace_corpus import mentions


def normalized(tree,tokens):
    if tree[0]=="number":
        return ("n",str(tokens[tree[1][0]]))
    return combine(tree[1],normalized(tree[2],tokens),normalized(tree[3],tokens))


def combine(k,l,r):
    if k in (0,2):
        l,r=sorted((l,r),key=repr)
    return ("o",k,l,r)


def parses(expr):
    exact,_,_=expression(expr)
    def level(t):
        if isinstance(t,ast.Constant):
            return ("n",str(Fraction(ast.get_source_segment(expr,t))))
        tag,_=OPS[type(t.op)]
        return combine(tag,level(t.left),level(t.right))
    return exact,level(ast.parse(expr,mode="eval").body)


def source_map(path):
    x=json.loads(path.read_text())
    res={a["source_id"]:a for a in x}
    if len(res)!=len(x): raise ValueError("duplicate identity")
    return res


def approve(source,proof,draft,reviews):
    # Do not approve changes to quantities in the story. Old final question can
    # move a fallback condition into the body but never add a new number.
    q=draft["body"]
    original=tuple(z for _,z in mentions(source["story"],words=True))
    visible=tuple(z for _,z in mentions(q,words=True))
    if Counter(original)!=Counter(visible): return "source_quantities_changed"
    if len(draft["queries"])!=2 or len(set(draft["queries"]))!=2:
        return "missing_distinct_queries"
    if any(not t.endswith("?") or any(n not in visible for _,n in mentions(t,words=True))
           for t in draft["queries"]):
        return "question_changes_numeric_facts"
    if any(r["ambiguity"] for r in reviews):
        return "independent_scope_objection"
    for i in range(2):
        v=Fraction(proof["answers"][i])
        ref=normalized(proof["tree"][i+2],original)
        units=set(r["units"][i] for r in reviews)
        goals=set(r["referents"][i] for r in reviews)
        if len(units)!=1 or len(goals)!=1 or "" in units or "" in goals:
            return "reviewers_disagree_on_units_or_goal"
        for r in reviews:
            k,s=parses(r["formulas"][i])
            if k!=v or s!=ref:
                return "reviewed_solution_differs_from_source"
    return "accepted_development_only"


def run(a):
    source=source_map(a.original)
    proofs=source_map(a.proofs)
    drafts=source_map(a.drafts)
    reviewed=[source_map(t) for t in a.review]
    if len({t.resolve() for t in a.review})!=2 or sha256(a.review[0].read_bytes()).digest()==sha256(a.review[1].read_bytes()).digest():
        raise ValueError("two distinct review artifacts required")
    if not set(drafts)<=set(source)==set(proofs) or any(set(t)!=set(drafts) for t in reviewed):
        raise ValueError("review set incomplete or original identity mismatch")
    outcomes={}
    accepted=[]
    for i,x in drafts.items():
        why=approve(source[i],proofs[i],x,[r[i] for r in reviewed])
        outcomes[i]=why
        if why=="accepted_development_only":
            accepted.append(dict(source_id=i,body=x["body"],queries=x["queries"],answers=proofs[i]["answers"]))
    counts=Counter(outcomes.values())
    if a.private_accepted is not None:
        t=a.private_accepted.with_suffix(".tmp")
        t.write_text(json.dumps(accepted,indent=2,ensure_ascii=True)+"\n");t.replace(a.private_accepted)
    return dict(reviewed=len(outcomes),accepted=len(accepted),counts=counts,outcomes=outcomes,
                draft_sha256=sha256(a.drafts.read_bytes()).hexdigest(),
                review_sha256=[sha256(t.read_bytes()).hexdigest() for t in a.review],
                scope="small blind quality check of original GSM train derivative; do not infer generalization or train before pilot gate")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("original","proofs","drafts"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--review",nargs=2,type=Path,required=True)
    p.add_argument("--private-accepted",type=Path)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
