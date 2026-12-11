"""Audit closed worker spans and explicitly logged inter-span boundaries."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from experiment_queue import atomic


def unix(hour,minute=0):
    return datetime(2026,12,11,hour,minute,tzinfo=timezone.utc).timestamp()


def union(intervals):
    out=[]
    for a,b in sorted(intervals):
        if not out or a>out[-1][1]:
            out.append([a,b])
        else:
            out[-1][1]=max(out[-1][1],b)
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--journal',type=Path,required=True)
    a=p.parse_args()
    start,end=unix(8),unix(14,30)
    rows=[]
    for f in a.journal.glob('events-20261211T*.jsonl'):
        rows.extend(r for l in f.read_text().splitlines() if l.strip()
                    for r in [json.loads(l)] if start<=r['time_unix']<end)
    rows.sort(key=lambda r:r['time_unix'])
    open_jobs={}
    spans=[]
    stops=Counter()
    actions=Counter()
    starts=[]
    orphans=Counter()
    for r in rows:
        code=r['event']; t=r['time_unix']; job=r.get('job')
        if code=='start':
            if job in open_jobs:
                orphans['overwritten_start']+=1
            open_jobs[job]=t
            starts.append(r)
        elif code in ('complete','failed'):
            if job not in open_jobs:
                orphans['terminal_without_start']+=1
                continue
            spans.append((open_jobs.pop(job),t))
            actions[code]+=1
        elif code=='job_budget_stop':
            stops[r['reason']]+=1
    assert not orphans and not open_jobs
    u=union(spans)
    active=sum(y-x for x,y in u)
    sorted_starts={r['time_unix']:r for r in starts}
    recorded=defaultdict(float)
    reason_count=Counter()
    largest=0
    large=0
    for (_,b),(c,_) in zip(u,u[1:]):
        gap=c-b
        row=sorted_starts[c]
        same='observed_idle_s' in row and abs(row['observed_idle_s']-gap)<0.05
        reason=row.get('previous_stop_reason') if same else None
        label=reason or 'unmatched'
        largest=max(largest,gap)
        large+=gap>=600
        recorded[label]+=gap
        reason_count[label]+=1
    edge=(u[0][0]-start)+(end-u[-1][1])
    no_closed=end-start-active
    assert abs(sum(recorded.values())+edge-no_closed)<1e-6
    half=[]
    for b in range(int(start),int(end),1800):
        sec=sum(max(0,min(y,b+1800)-max(x,b)) for x,y in u)
        half.append((datetime.fromtimestamp(b,timezone.utc).strftime('%H:%M'),round(sec,6)))
    atomic(a.out,dict(route='post_v422_worker_gap_audit',utc_window='2026-12-11 08:00–14:30',
        window_seconds=end-start, closed_worker_seconds=active, no_closed_worker_seconds=no_closed,
        closed_worker_fraction=active/(end-start), terminal_receipts=dict(actions),
        local_budget_stop_reason_counts=dict(stops), edge_unattributed_seconds=edge,
        preceding_dispatch_stop_code_seconds=dict(recorded), preceding_dispatch_stop_code_counts=dict(reason_count),
        longest_internal_gap_seconds=largest,internal_gaps_at_least_600s=large,
        half_hour_worker_wall_seconds=half, incomplete_pairs=dict(orphans)))


if __name__=='__main__':
    main()
