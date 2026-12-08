"""Pinned official GSM8K TRAIN-only audit; arithmetic eligibility, NOT semantic gold."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import time

PIN = "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465"
SOURCE = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl"
MIT = "https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE"
MARK = re.compile(r"<<([^<>]*)>>")
CALC = re.compile(r"\s*([0-9]+)\s*([+-])\s*([0-9]+)\s*=\s*([0-9]+)\s*")
FINAL = re.compile(r"####\s*([0-9]+)\s*\Z")
DIGIT = re.compile(r"[0-9]+")
# Decimals, times, fractions, grouped numbers, embedded identifiers and explicit negative signs.
NONPHYSICAL_DIGITS = re.compile(r"[0-9][.,:/-][0-9]|\b[a-zA-Z]+[0-9]|[0-9][a-zA-Z]+\b|(?<![0-9])-\s*[0-9]")


def screen(row, extra_digits=0):
    q, explanation = row["question"], row["answer"]
    spans = MARK.findall(explanation)
    if len(spans) != 2 or explanation.count("<<") != 2 or explanation.count(">>") != 2:
        return "not_exactly_two_marked_calculations", None
    m = [CALC.fullmatch(s) for s in spans]
    if not all(m):
        return "calculation_not_binary_integer_add_or_sub", None
    a, op1, b, c = m[0].groups()
    d, op2, e, f = m[1].groups()
    a,b,c,d,e,f = map(int,(a,b,c,d,e,f))
    if c != (a+b if op1=="+" else a-b) or f != (d+e if op2=="+" else d-e):
        return "invalid_marked_arithmetic", None
    if d==c and e!=c:
        third = e
    elif op2=="+" and e==c and d!=c:
        third = d
    else:
        return "no_unambiguous_required_prior_result_dependency", None
    final = FINAL.search(explanation)
    if final is None or int(final.group(1)) != f:
        return "final_marker_not_single_matching_integer", None
    if max(a,b,c,d,e,f) > 31:
        return "quantity_intermediate_or_answer_outside_0_31", None
    if len({a,b,third})!=3:
        return "source_literals_not_three_distinct_values", None
    if NONPHYSICAL_DIGITS.search(q):
        return "complex_digit_spelling_rejected", None
    vals = list(map(int,DIGIT.findall(q)))
    if len(vals)<3 or len(vals)>3+extra_digits:
        return "raw_digit_count_outside_gate", None
    if any(vals.count(x)!=1 for x in (a,b,third)):
        return "source_literal_not_unique_raw_digit_mention", None
    if any(x>31 for x in vals):
        return "raw_candidate_outside_0_31", None
    plan = [vals.index(a), 1 if op1=="+" else -1, vals.index(b),
            1 if op2=="+" else -1, vals.index(third)]
    i,s,j,t,k=plan
    assert vals[i]+s*vals[j]+t*vals[k] == f
    return None, {"text":q,"status":"unique","plan":plan,"answer":f}


def audit(records, extra):
    rejected, retained, seen = Counter(), [], set()
    for index, row in enumerate(records):
        reason, picked = screen(row, extra)
        if reason is not None:
            rejected[reason]+=1
        elif picked["text"] in seen:
            rejected["duplicate_exact_question"]+=1
        else:
            seen.add(picked["text"])
            retained.append({"id":f"gsm8k-train-{index}",**picked})
    assert len(retained)+sum(rejected.values())==len(records)
    canonical=json.dumps(sorted(seen),ensure_ascii=False,separators=(",",":")).encode()
    summary={"accepted":len(retained),"exclusive_rejections_in_gate_order":dict(rejected),
             "accepted_text_sha256":hashlib.sha256(canonical).hexdigest(),
             "op_signature":dict(Counter(str((r["plan"][1],r["plan"][3])) for r in retained))}
    return summary,retained


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--accepted-private",type=Path,
                        help="optional audit candidates only, /tmp only; requires human semantic verification")
    arg=parser.parse_args()
    if arg.threads!=1:
        parser.error("serial standard-library audit; --threads must be 1")
    if arg.accepted_private is not None and Path("/tmp") not in arg.accepted_private.resolve().parents:
        parser.error("candidate data must stay under /tmp")
    started=time.process_time()
    blob=arg.source.read_bytes()
    got=hashlib.sha256(blob).hexdigest()
    if got!=PIN:
        raise SystemExit("refusing unpinned input: "+got)
    rows=[json.loads(line) for line in blob.splitlines()]
    primary,retained=audit(rows,0)
    relaxed,_=audit(rows,2)
    report={"source":SOURCE,"source_license":MIT,"source_sha256":got,"source_rows":len(rows),
            "split":"train","results":{"primary_exactly_3_raw_digits":primary,
                                      "secondary_up_to_2_distractor_digits":relaxed},
            "limitations":[
                "Trace arithmetic and numeric token provenance only. Digit mentions are not verified semantic physical roles.",
                "A reviewer must verify initial stock/event ordering/actor and whether raw text alone supports the target before training.",
                "Secondary only relaxes raw digit count; the 0–31 bound, distinct source values and unique matching mentions still apply.",
                "Fingerprint is sorted accepted exact texts encoded as compact UTF-8 JSON.",
            ],"cpu_seconds":time.process_time()-started}
    dst=arg.out if arg.out.suffix==".json" else arg.out/"result.json"
    dst.parent.mkdir(parents=True,exist_ok=True)
    dst.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    if arg.accepted_private is not None:
        arg.accepted_private.write_text("".join(json.dumps({**r,"semantic_verified":False})+"\n" for r in retained))


if __name__=="__main__":
    main()
