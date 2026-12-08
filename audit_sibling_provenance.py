"""Independently recalculate the audited pair strata and source role consensus."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from compile_sibling_goal_training import ACCEPTED,strata_met
from learned_gsm_baseline import read
from neural_trace_corpus import mentions


def index(path):
    raw=path.read_bytes()
    q=json.loads(raw)
    m={i["source_id"]:i for i in q}
    if len(q)!=len(m): raise ValueError("duplicate source identity")
    return m,sha256(raw).hexdigest()


def aliases(t,path=""):
    if t[0]=="number":
        return {path:set(t[1])} if len(t[1])!=1 else {}
    return {**aliases(t[2],path+"L"),**aliases(t[3],path+"R")}


def run(a):
    q,h=index(a.accepted)
    gold,gh=index(a.proofs)
    panel,ph=index(a.panel)
    e=json.loads(a.evidence.read_text())
    b_raw=a.bindings.read_bytes();b=json.loads(b_raw)
    bh=sha256(b_raw).hexdigest()
    if h!=ACCEPTED or ph!=e["compiled_sha256"] or bh!=e["binding_review_sha256"] or gh!=b["proof_manifest_sha256"]:
        raise ValueError("proof snapshot digest mismatch")
    if set(q)!=set(panel) or not e["fit_ready"]:
        raise ValueError("not complete balanced source")
    source=read(a.gsm,"train")
    a0=json.loads(a.reviewer_a.read_text())
    a1=json.loads(a.reviewer_b.read_text())
    if a0["mapping"]!=a1["mapping"] or a0["annotation_id"]==a1["annotation_id"]:
        raise ValueError("independent role inventories disagree")
    rows={};checked=Counter()
    for i,k in panel.items():
        raw=gold[i]["tree"]
        roots=tuple(sorted((raw[2][1],raw[3][1])))
        family="/".join(map(str,roots))
        if family!=k["family"] or sorted(gold[i]["roots"])!=list(roots):
            raise ValueError("recorded strata differ from branch tree")
        checked[family]+=1
        mapping=a0["mapping"].get(str(i),{})
        need=aliases(raw)
        compiled=b["bindings"].get(str(i),{})
        if not set(mapping)==set(need)==set(compiled):
            raise ValueError("missing independently matched bound leaves")
        if mapping:
            body=q[i]["body"].strip()
            v=mentions(source[i]["question"],words=True)
            w=mentions(body,words=True)
            for path,n in mapping.items():
                c=compiled[path]
                if n not in need[path] or n!=c["slot"] or list(v[n][0])!=c["original_offsets"] or list(w[n][0])!=c["body_offsets"]:
                    raise ValueError("proof path mismatched reviewed physical spans")
            rows[i]=len(mapping)
    if not strata_met(checked) or dict(checked)!=e["strata"]:
        raise ValueError("insufficient verified actual stratum counts")
    return dict(compiled_pairs=len(panel),verified_actual_strata=checked,independent_alias_cases=rows,
                alias_leaves_verified=sum(rows.values()),panel_sha256=ph,
                reviewer_artifact_sha256=[sha256(f.read_bytes()).hexdigest() for f in (a.reviewer_a,a.reviewer_b)],
                note="two independent role reviews consolidated as slot IDs; hash-linked provenance, not digital signatures")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gsm","accepted","proofs","panel","evidence","bindings","reviewer-a","reviewer-b"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    print(json.dumps(run(p.parse_args()),indent=2,allow_nan=False))
