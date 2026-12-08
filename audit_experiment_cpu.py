"""Attribute only explicit CPU seconds in temporally matched VM-Math result files."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path

from audit_experiment_ledger import summary


LIMIT=2_000_000


def valid_number(v):
    return type(v) in (float,int) and math.isfinite(v) and v>=0


def extract(result,root,state):
    p=result.resolve()
    if not p.is_relative_to(root) or p.suffix!=".json":
        return None,"out_of_result_scope"
    if not p.is_file():
        return None,"missing_result_file"
    st=p.stat()
    if st.st_size<2 or st.st_size>LIMIT:
        return None,"out_of_size_scope"
    # Reject stale result from earlier attempt or later recomputation.
    if not state["started_unix"]-2 <= st.st_mtime <= state["finished_unix"]+2:
        return None,"result_time_mismatch"
    raw=p.read_bytes()
    try:
        d=json.loads(raw)
    except (UnicodeDecodeError,ValueError):
        return None,"unreadable_result"
    if not isinstance(d,dict) or not valid_number(d.get("cpu_seconds")):
        return None,"no_explicit_cpu_seconds"
    cpu=d["cpu_seconds"]
    leased=state["finished_unix"]-state["started_unix"]
    threads=state.get("threads")
    if type(threads) is not int or not 1<=threads<=256 or cpu>(leased+2)*threads*1.10:
        return None,"cpu_exceeds_attribution_bound"
    if st.st_mtime!=p.stat().st_mtime or st.st_size!=p.stat().st_size:
        return None,"result_changed_during_read"
    return dict(cpu_seconds=round(cpu,3),result_sha256=sha256(raw).hexdigest()),None


def audit(queue,manifest,root,worktree,after,before):
    time=summary(queue,after,before)
    lookup={v["id"]:v["expected"] for v in manifest["jobs"]}
    details=[];missing=Counter()
    root=root.resolve()
    for j in time["jobs"]:
        id=j["job"]; st=queue[id]
        if j["status"]!="complete":
            missing["failed_jobs_not_attributed"]+=1;continue
        hint=lookup.get(id)
        if not hint:
            missing["manifest_missing"]+=1;continue
        row,why=extract(worktree/Path(hint),root,st)
        if row is None:
            missing[why]+=1
        else:
            details.append(dict(job=id,**row))
    return dict(utc_window=time["utc_window"],queue_counts=time["job_counts"],attributed_complete=len(details),
                counted_cpu_seconds=round(sum(x["cpu_seconds"] for x in details),3),
                omitted=dict(missing),results=details,
                note="Only matching completed results with explicit in-process CPU seconds; excludes jobs without metrics, failed or replaced attempts, external tools and all Dots quota.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue",type=Path);p.add_argument("manifest",type=Path)
    p.add_argument("--result-root",type=Path,required=True);p.add_argument("--worktree",type=Path,required=True)
    p.add_argument("--from-utc",required=True);p.add_argument("--to-utc",required=True)
    a=p.parse_args()
    def parse(s):
        return datetime.fromisoformat(s.replace("Z","+00:00")).timestamp()
    print(json.dumps(audit(json.loads(a.queue.read_text()),json.loads(a.manifest.read_text()),a.result_root,
        a.worktree,parse(a.from_utc),parse(a.to_utc)),indent=2,sort_keys=True))
