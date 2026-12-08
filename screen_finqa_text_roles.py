"""Count authentic, compact FinQA prose candidates before semantic review."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from operator import add,mul,sub,truediv
from pathlib import Path
import re
import resource
from time import perf_counter,process_time

from audit_aggregate_width import Deny,key
from learned_gsm_baseline import tokens
from learned_trace_planner import WORDS
from neural_trace_corpus import mentions

REV="0f16e2867befa6840783e58be38c9efb9229d742"
HASH={"train":"49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6",
      "dev":"a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51",
      "test":"831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc"}
N={"train":6251,"dev":883,"test":1147}
FILING=re.compile(r"([^/]+)/([0-9]{4})/page_\d+\.pdf-\d+$",re.I)
OP=re.compile(r"(add|subtract|multiply|divide)\(([^,()]+),\s*([^,()]+)\)")
FX={"add":add,"subtract":sub,"multiply":mul,"divide":truediv}


def source(x):
    m=FILING.fullmatch(x["id"])
    return None if not m else (m[1].upper(),m[2])


def rows(paths,split):
    raw=(paths/f"FinQA-{REV[:7]}-{split}.json").read_bytes()
    if sha256(raw).hexdigest()!=HASH[split]:raise ValueError("wrong exact FinQA source")
    j=json.loads(raw)
    if len(j)!=N[split]:raise ValueError("wrong exact FinQA split")
    return j


def provenance(row):
    q=row["qa"]
    gold=q["gold_inds"]
    if not gold or any(not re.fullmatch(r"text_\d+",k) for k in gold):return "has_table_or_no_support",None
    front,back=row["pre_text"],row["post_text"]
    corpus=front+back
    ix=sorted(int(k[5:]) for k in gold)
    if not all(0<=k<len(corpus) for k in ix):return "broken_index",None
    if any(" ".join(corpus[k].split())!=" ".join(gold[f"text_{k}"].split()) for k in ix):
        return "indexed_text_differs",None
    lo,hi=ix[0],ix[-1]+1
    if lo<len(front)<hi:return "supports_cross_missing_table",None
    core=" ".join(corpus[lo:hi]).strip()
    if not core:return "empty",None
    return None,dict(start=lo,stop=hi,context=core,question=q["question"],support=ix)


def verified(row,entry):
    q=row["qa"]
    original=q["program"].strip()
    links=list(OP.finditer(original))
    if not 1<=len(links)<=4 or ",".join(z[0] for z in links).replace(" ","")!=original.replace(" ",""):
        return "unknown_operations",None
    x=entry["context"]+" "+entry["question"]
    if 1+len(tokens(x))>WORDS:return "over_model_context",None
    leaves=[v for _,v in mentions(x,words=True)]
    if not 2<=len(leaves)<=18:return "over_model_quantity_scope",None
    outs=[]
    referenced=set()
    try:
        for tag,a,b in (z.groups() for z in links):
            def lift(k):
                k=k.strip()
                if re.fullmatch(r"#\d+",k):
                    i=int(k[1:])
                    if i>=len(outs):raise ValueError("forward_register_reference")
                    return outs[i]
                if not re.fullmatch(r"-?\d[\d,]*(?:\.\d+)?",k):
                    raise ValueError("implicit_or_unsupported_literal")
                val=Fraction(k.replace(",",""))
                if leaves.count(val)!=1:raise ValueError("missing_or_ambiguous_visible_literal")
                referenced.add(leaves.index(val))
                return val
            v=FX[tag](lift(a),lift(b))
            if max(v.numerator.bit_length(),v.denominator.bit_length())>80:raise ValueError("reference_magnitude")
            outs.append(v)
        target=Fraction(str(q["exe_ans"]).replace(",",""))
    except ValueError as ex:return str(ex) if str(ex) in {"forward_register_reference","implicit_or_unsupported_literal","missing_or_ambiguous_visible_literal","reference_magnitude"} else "bad_reference",None
    except ZeroDivisionError:return "division_by_zero",None
    if abs(outs[-1]-target)>Fraction(1,200000):return "different_archive_target",None
    if len(referenced)<2:return "not_two_distinct_roles",None
    return None,dict(n_ops=len(links),operators=[z[1] for z in links],program=original,answer=str(target),
        quantity_roles=len(referenced),distractor_quantities=len(leaves)-len(referenced))


def run(a):
    wall,cpu=perf_counter(),process_time()
    dev=rows(a.source,"dev")+rows(a.source,"test")
    docs={source(x) for x in dev}-{None};companies={x[0] for x in docs}
    # Near-copy control uses plain questions and exact support-window text
    # fingerprints from official development and test, not their answer labels.
    outside=Deny(x["qa"]["question"] for x in dev)
    textseen=Deny(v["context"] for d in dev if (v:=provenance(d)[1]) is not None)
    fit=rows(a.source,"train")
    counts=Counter();company_ids=set();eligible=[]
    for r in fit:
        sid=source(r)
        if sid is None:counts["unknown_filing"]+=1;continue
        company_ids.add(sid[0])
        missing,z=provenance(r)
        if missing:counts[missing]+=1;continue
        counts["exact_plain_text_support"]+=1
        miss,pr=verified(r,z)
        if miss:counts[miss]+=1;continue
        counts["arithmetically_screened"]+=1
        counts[f"arithmetically_screened_{pr['n_ops']}_ops"]+=1
        if sid in docs:
            counts["screened_shared_filing"]+=1
            continue
        if outside.reason(key(z["question"])) or textseen.reason(key(z["context"])):
            counts["screened_devtest_nearcopy"]+=1
            continue
        counts["filing_and_duplicate_safe"]+=1
        if sid[0] in companies:
            counts["safe_filing_company_seen"]+=1
        else:
            counts["safe_and_new_company"]+=1
            eligible.append(dict(id=r["id"],company=sid[0],file_period=sid[1],**z,**pr))
    eligible.sort(key=lambda r:(r["n_ops"]<2,sha256(r["id"].encode()).hexdigest()))
    best=[];seen=set()
    for x in eligible:
        if len(best)>=40:break
        if x["company"] in seen:continue
        seen.add(x["company"]);best.append(x)
    raw=json.dumps(best,ensure_ascii=False,separators=(",",":")).encode()
    temp=a.private.with_suffix(".tmp");temp.write_bytes(raw);temp.replace(a.private)
    return dict(revision=REV,source_hashes=HASH,train_rows=len(fit),dev_test_rows=len(dev),
        train_companies=len(company_ids),dev_test_companies=len(companies),counts=counts,
        company_held_candidates=len(eligible),sample=len(best),sample_by_ops=Counter(x["n_ops"] for x in best),
        packet_sha256=sha256(raw).hexdigest(),status="SCREEN_ONLY_NOT_TRAIN_READY",
        scope="No gold table; contiguous source support; literal physical proof; no dev/test filing or near-copy, held companies required for packet",
        wall_seconds=perf_counter()-wall,cpu_seconds=process_time()-cpu,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--private",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
