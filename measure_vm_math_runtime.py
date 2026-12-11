"""Measure execution coverage and observed gaps from canonical VM-Math queue events."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

OBSERVATION_ONLY={"available_after_interruption","interruption_unrecoverable","complete_recovered_receipt"}
TERMINAL={"complete","failed"}|OBSERVATION_ONLY
def iso(t):
    return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec="microseconds").replace("+00:00","Z")

def read_events(paths, e_max):
    errors=0; seen=set(); rows=[]
    for path in paths:
        for line in Path(path).read_text().splitlines():
            try:
                r=json.loads(line)
                if not isinstance(r,dict) or not isinstance(r.get("time_unix"),(int,float)) or "event" not in r:
                    raise ValueError("invalid event")
                if r["time_unix"]>e_max:continue
                sig=json.dumps(r,sort_keys=True,allow_nan=False)
                if sig not in seen:rows.append(r);seen.add(sig)
            except (ValueError,TypeError):
                errors+=1
    return sorted(rows,key=lambda r:r["time_unix"]),errors

def union(xs):
    out=[]
    for a,b in sorted(xs):
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:out.append((a,b))
    return out

def summarize(rows, as_of):
    opens={}; ends=Counter(); observed=[]; complete=[]; anomalies=Counter(); markers=[]
    first=None
    for r in rows:
        t=r["time_unix"]; k=r.get("job"); typ=r["event"]
        if typ=="start" and k:
            if first is None:first=t
            if k in opens:anomalies["replaced_start_without_terminal"]+=1
            opens[k]=t
        elif typ in TERMINAL and k:
            a=opens.pop(k,None)
            if a is None:
                if typ not in OBSERVATION_ONLY:anomalies["terminal_without_start"]+=1
                continue
            ends[typ]+=1
            if typ in OBSERVATION_ONLY:
                anomalies["observation_without_exact_end_not_credited"]+=1
            else:
                observed.append((a,t));complete.extend([(a,t)] if typ=="complete" else [])
        elif typ=="waiting_to_resume":
            markers.append((t,r.get("reason","not_logged"),r.get("pending")))
    if first is None:return {"no_observed_starts":True,"as_of":iso(as_of)}
    for _ in opens:anomalies["unfinished_duration_not_credited"]+=1
    active=union(observed); by=defaultdict(float); gaps=[]
    mt=[m[0] for m in markers]
    def gap(a,b,trailing=False):
        if a>=b:return
        # Carry only a marker from within this gap. Existing elapsed uncovered time
        # before its first marker has no label, rather than being filled by assumption.
        lo=bisect_right(mt,a); hi=bisect_right(mt,b)
        last=a; reason="between_jobs_or_unobserved"
        for t,reason_after,_ in markers[lo:hi]:
            by[reason]+=t-last;last=t;reason=reason_after
        by[reason]+=b-last
        gaps.append({"start":iso(a),"end":iso(b),"s":b-a,"last_reason":reason,"ongoing_at_snapshot":trailing})
    a=first
    for x,y in active:
        gap(a,x);a=y
    gap(a,as_of,True)
    wall=as_of-first
    credited=sum(b-a for a,b in active);good=sum(b-a for a,b in union(complete))
    return {"window_start":iso(first),"as_of":iso(as_of),"wall_s":wall,
            "recorded_execution_union_s":credited,"completed_execution_union_s":good,
            "recorded_execution_percent":100*credited/wall if wall>0 else 0,
            "not_covered_by_closed_execution_s":wall-credited,"terminal_counts":ends,
            "coverage_cautions":anomalies,"gap_reason_seconds":{k:v for k,v in by.items() if v>0},
            "gaps":gaps}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--at",type=float,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    events,errors=read_events(sorted(a.state.glob("events-*.jsonl")),a.at)
    r=summarize(events,a.at);r["malformed_event_lines"]=errors
    with a.out.open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,sort_keys=True)
if __name__=="__main__":main()
