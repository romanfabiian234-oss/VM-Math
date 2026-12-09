"""Reconcile public author metadata only; no theorem text or proof body parsed."""
import argparse,hashlib,json,re
from collections import Counter
from pathlib import Path

BLOBS={"original.md":"46f53d613f4233dac353ba269e96ec8269e35103",
       "hash.md":"5cea6370e9f973792915ae204d8c70c5accb0c9f"}
PATTERN=r"^- \*\*(\d+)\*\* \| (\w+) \| provable=(\w+) \| error=(\w+)\s*$"
STRUCTURAL={"weaker","stronger","incomparable"}
PREMISES={"missing_premise","missing_implicit_premise"}
ALL=set(range(1,368))


def section(s,title):
    return next(piece for piece in s.split("\n## ") if piece.startswith(title+"\n") or piece.startswith(title+" ("))


def table(s,title):
    return dict((label,int(num)) for label,num in re.findall(r"^\| (\w+) \| (\d+) \|\s*$",section(s,title),re.M))


def read(p):
    b=p.read_bytes()
    assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==BLOBS[p.name]
    s=b.decode()
    matched=re.findall(PATTERN,s,re.M)
    d={int(i):(f,truth,e) for i,f,truth,e in matched}
    assert len(matched)==len(d) and set(d)<=ALL
    counts=Counter(r[0] for r in d.values())
    counts["faithful"]=len(ALL)-len(d)
    assert counts==table(s,"Faithfulness Summary")
    assert Counter(r[1] for r in d.values())==table(s,"Provability")
    assert Counter(r[2] for r in d.values())==table(s,"Error Types")
    return d


def audit(directory):
    a,b=(read(directory/f) for f in ("original.md","hash.md"))
    intersection=a.keys()&b.keys()
    counts={
      "same_problem_ids":len(ALL),
      "both_flagged":len(intersection),
      "only_original_flagged":len(a)-len(intersection),
      "only_hash_flagged":len(b)-len(intersection),
      "neither_flagged":len(ALL)-len(a.keys()|b.keys()),
      "changed_error_class_within_overlap":sum(a[i][2]!=b[i][2] for i in intersection),
      "changed_structural_verdict_within_overlap":sum(a[i][0]!=b[i][0] for i in intersection),
    }
    by={}
    for key,data in (("original",a),("hash",b)):
        by[key]=dict(flagged=len(data),
          provable_yes_but_structurally_unfaithful=sum(f in STRUCTURAL and t=="true" for f,t,_ in data.values()),
          structurally_unfaithful=sum(f in STRUCTURAL for f,_,_ in data.values()),
          missing_explicit_or_implicit_premise=sum(e in PREMISES for _,_,e in data.values()),
          ambiguous_or_incorrect_natural_source=sum(f not in STRUCTURAL for f,_,_ in data.values()))
    p1={i for i,r in a.items() if r[2] in PREMISES}
    p2={i for i,r in b.items() if r[2] in PREMISES}
    return dict(git_blobs=BLOBS,overlap_counts=counts,variants=by,
                distinct_root_ids_with_premise_error=len(p1|p2),premise_error_on_both=len(p1&p2),
                mathematically_reverified_cases=0,source_statement_payloads_opened=0,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
