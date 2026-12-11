"""Soundness-oriented selective resolver for explicit request evidence."""
import argparse
import collections
import hashlib
import re
from pathlib import Path

from experiment_queue import atomic
from research_formal_answer_shape_v651 import load,parse,shape,SOURCES

BLOCK=re.compile(r"\b(?:as a function of|in terms of|for each|for every|express the answer in the form|give all|characterize all)\b")
TERMS=r"find|determine|compute|evaluate|prove|show|decide|list|classify|is there|does there exist|can|how many|for which|what is|what are"
START=re.compile(r"(?:^|[.!?]\s+|\n)\s*("+TERMS+r")\b")
ALL=re.compile(r"^(?:find|determine|list|classify)\s+(?:exactly\s+)?all\s+(?:the\s+)?")
COUNT=re.compile(r"^(?:how many\b|(?:find|determine|compute)\s+the\s+(?:number|probability|value)\b|what is the\s+(?:largest|smallest|maximum|minimum|number|probability|value)\b)")
PROOF=re.compile(r"^(?:prove or disprove|is there|does there exist|can)\b")
RESULT_TYPES=("scalar","set","function","proposition","compound","other")


def choose(text):
    t=text.lower().replace("\\("," ").replace("\\)"," ")
    t=re.sub(r"\b(?:hint|note|remark)\s*:",":",t)
    anchors=list(START.finditer(t))
    if not anchors:
        return None,"no_concrete_request_at_boundary"
    # Multiple directives may ask for different objects; no guess.
    if len(anchors)!=1:
        return None,"more_than_one_explicit_directive"
    s=t[anchors[0].start(1):].strip()
    if ALL.match(s) or s.startswith("for which "):
        return "set","explicit_complete_collection"
    if PROOF.match(s):
        return "proposition","explicit_truth_or_existence"
    if COUNT.match(s):
        if BLOCK.search(t):
            return None,"parametric_or_form_sensitive"
        return "scalar","explicit_numerical_kind"
    return None,"no_covered_output_kind"


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--inputs",type=Path,required=True)
    args=p.parse_args()
    rows,_=parse(load(args.inputs))
    # 15 already inspected examples from each broad shape stratum of Putnam remain out.
    inspected=set()
    for role in ("function","proposition","compound","set","scalar"):
        d=sorted((r for r in rows if r["source"]=="putnam_solving" and shape(r["atype"])==role),
                 key=lambda r:hashlib.sha256(("scope-inspect-653:"+r["id"]).encode()).hexdigest())[:3]
        inspected.update(r["id"] for r in d)
    stats={}
    for source in SOURCES:
        rr=[r for r in rows if r["source"]==source and (source!="putnam_solving" or r["id"] not in inspected)]
        counts=collections.Counter()
        evaluation=collections.defaultdict(collections.Counter)
        for x in rr:
            g=shape(x["atype"])
            guess,e=choose(x["problem"])
            counts[e]+=1
            d=evaluation[str(guess)]
            d["n"]+=1
            d["exact_declared_shape"]+=guess==g
            if guess is not None and guess!=g:
                d["wrong_gold_"+g]+=1
        cov=sum(v["n"] for k,v in evaluation.items() if k!="None")
        hits=sum(v["exact_declared_shape"] for k,v in evaluation.items() if k!="None")
        stats[source]=dict(n=len(rr),covered=cov,exact_covered=hits,reason=dict(counts),
            predictions={k:dict(v) for k,v in evaluation.items()})
    atomic(args.out,dict(route="explicit_text_evidence_selective_routing_not_math_accuracy",
        manually_inspected_excluded=len(inspected),sources=stats))
if __name__=="__main__":
    main()
