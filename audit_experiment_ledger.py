"""Summarize verified queue timing without exposing local paths or quota data."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import json
import math
from pathlib import Path


def iso(epoch):
    return datetime.fromtimestamp(epoch,timezone.utc).isoformat().replace("+00:00","Z")


def coverage(intervals):
    by_time=Counter()
    for start,end in intervals:
        if not (math.isfinite(start) and math.isfinite(end) and 0<=start<=end):
            raise ValueError("invalid interval")
        if end>start:
            by_time[start]+=1
            by_time[end]-=1
    last=None;live=peak=0;union=0.
    for t in sorted(by_time):
        if last is not None and live:
            union+=t-last
        live+=by_time[t]
        peak=max(peak,live)
        last=t
    return union,peak


def summary(queue,after,before):
    if before<after:
        raise ValueError("reversed time window")
    jobs=[]
    excluded=Counter()
    intervals=[]
    times=[]
    for job,state in sorted(queue.items()):
        kind=state.get("status")
        a,b=state.get("started_unix"),state.get("finished_unix")
        if kind not in {"complete","failed"} or type(a) not in (float,int) or type(b) not in (float,int):
            excluded["unfinished_or_missing_clock"]+=1
            continue
        if not (after<=a<=b<=before):
            excluded["not_entirely_in_window_or_bad_clock"]+=1
            continue
        sampled=state.get("peak_rss_mib")
        wall=state.get("wall_s")
        threads=state.get("threads")
        jobs.append(dict(job=job,status=kind,started=iso(a),finished=iso(b),
                         measured_elapsed_seconds=round(wall,3) if isinstance(wall,(int,float)) else None,
                         leased_interval_seconds=round(b-a,3),sampled_rss_mib=sampled,threads=threads,
                         attempts=state.get("attempts")))
        intervals.append((a,b))
        if isinstance(wall,(int,float)):
            times.append(wall)
    union,peak=coverage(intervals)
    return dict(utc_window=[iso(after),iso(before)],job_counts=dict(Counter(j["status"] for j in jobs)),
                skipped_records=dict(excluded),known_interval_sum_seconds=round(sum(b-a for a,b in intervals),3),
                known_interval_union_seconds=round(union,3),peak_concurrent_observed=peak,
                sum_child_wall_when_available=round(sum(times),3),
                max_individual_sampled_rss_mib=max((j["sampled_rss_mib"] or 0 for j in jobs),default=0),
                note="Completed snapshot intervals only; may miss interrupted attempts. Interval seconds are not CPU seconds, agent active time, or account usage.",
                jobs=jobs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue",type=Path)
    p.add_argument("--from-utc",required=True)
    p.add_argument("--to-utc",required=True)
    a=p.parse_args()
    def parse(x):
        return datetime.fromisoformat(x.replace("Z","+00:00")).timestamp()
    q=json.loads(a.queue.read_text())
    print(json.dumps(summary(q,parse(a.from_utc),parse(a.to_utc)),indent=2,sort_keys=True))
