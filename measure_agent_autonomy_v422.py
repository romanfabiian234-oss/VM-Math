"""Aggregate time-bounded agent observations and actual worker journals, without guessing uptime."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime,timezone
import json
from pathlib import Path
from measure_vm_math_runtime import read_events, union, iso

def ts(x):
    return datetime.fromisoformat(x.replace('Z','+00:00')).timestamp() if isinstance(x,str) else float(x)

def subtract(a,b,waits):
    pieces=[]
    for c,d in union([(max(a,c),min(b,d)) for c,d in waits if min(b,d)>max(a,c)]):
        if c>a:pieces.append((a,c))
        a=max(a,d)
    if a<b:pieces.append((a,b))
    return pieces

def calculate(notes,events,start,end):
    def clipped(a,b):return (max(start,a),min(end,b))
    def total(intervals):return sum(b-a for a,b in union([(a,b) for a,b in intervals if b>a]))
    notes=[r for r in notes if r['t']<=end]
    used=defaultdict(list)
    for r in notes:
        if r.get('id'):used[r['id']].append(r)
    agent=[]; envelopes=[]; explicit_wait=[]
    for ident, rows in sorted(used.items(),key=lambda p:p[1][0]['t']):
        wakes=[x for x in rows if x['event']=='wake']
        if not wakes:
            continue
        w=wakes[0]
        a=ts(w.get('start_utc',w.get('automation_started_utc',w['t'])))
        e=next((r for r in reversed(rows) if r['event']=='pre_final'),None)
        b=e['t'] if e else rows[-1]['t']
        lo,hi=clipped(a,b)
        if hi<=lo:continue
        waits=[]; anchor=None
        for row in rows:
            if row['event']=='tool_wait_start':anchor=row['t']
            if row['event']=='tool_wait_end' and anchor is not None:
                waits.append((anchor,row['t']));anchor=None
        if anchor is not None:waits.append((anchor,hi))
        active=subtract(lo,hi,waits)
        agent+=active
        wait_only=subtract(lo,hi,active)
        explicit_wait+=wait_only
        envelopes.append(dict(id=ident,first=iso(lo),last=iso(hi),observed_envelope_s=hi-lo,
             agent_work_proxy_s=total(active),recorded_passive_wait_s=total(wait_only),
             termination=e.get('reason') if e else 'no_authoritative_end_only_last_marker',
             trigger=w.get('trigger'),actual_work_events=sum(x['event'] in ('decision','result') for x in rows),
             last_wake_ingress=iso(w['t'])))
    starts={}; intervals=[]; jobs=[]; unclosed=[]
    for x in events:
        k=x.get('job');t=x['time_unix']; e=x['event']
        if not k or t>end:continue
        if e=='start':
            if k in starts:unclosed.append((k,starts[k]))
            starts[k]=t
        if e in ('complete','failed','available_after_interruption','complete_recovered_receipt','interruption_unrecoverable') and k in starts:
            a=starts.pop(k)
            if t<=start:continue
            if e in ('complete','failed'):
                lo,hi=clipped(a,t)
                if hi>lo:
                    intervals.append((lo,hi))
                    jobs.append(dict(job=k,start=iso(lo),end=iso(hi),wall_s=hi-lo,status=e))
            else:unclosed.append((k,a))
    unclosed+=list(starts.items())
    covered=union([(a,b) for a,b in agent+intervals if b>a])
    computed=total(intervals);observed=total(agent); combined=total(covered)
    gaps=[]; last=start
    for a,b in covered+[(end,end)]:
        if a>last:
            # Boundary coincidence, not simply an earlier/later envelope. Otherwise
            # a 0.2 s executor-return tail in a live turn inherits a distant fallback.
            before=next((s for s in reversed(envelopes) if abs(ts(s['last'])-last)<.001),None)
            after=next((s for s in envelopes if abs(ts(s['first'])-a)<.001),None)
            wait_tail=any(c-.001<=last<=a<=d+.001 for c,d in explicit_wait)
            reason=('accepted_immediate_handoff_wait' if after and 'immediate' in (after['trigger'] or '') and before
                    else 'existing_schedule_fallback' if after and 'schedule' in (after['trigger'] or '') and before
                    else 'explicit_wait_tail_after_compute' if wait_tail
                    else 'scoring_window_tail_after_last_science_marker' if abs(a-end)<.001 and before
                    else 'no_observed_agent_or_compute_cause_not_established')
            gaps.append(dict(first=iso(last),last=iso(a),duration_s=a-last,observed_context=reason))
        last=max(last,b)
    return dict(window_start=iso(start),window_end=iso(end),window_wall_s=end-start,
                agent_observed_envelope_s=observed,closed_worker_union_s=computed,explicit_agent_wait_s=total(explicit_wait),
                overlap_s=observed+computed-combined,coverage_union_s=combined,
                gap_duration_s=end-start-combined,agent_envelopes=envelopes,closed_jobs=jobs,
                no_exact_end_jobs=[k for k,t in unclosed if start<=t<=end],
                inter_turn_uncovered_gaps=gaps,markers=dict(Counter(r['event'] for r in notes if start<=r['t']<=end)),
                cautions='Agent observation excludes explicitly logged passive waits, but otherwise includes tools and reasoning gaps, not CPU or exact typing/turn close. Uncovered time is not proof all work stopped. Only paired, observed timed worker starts/ends were credited.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--state',type=Path,required=True);p.add_argument('--start',required=True);p.add_argument('--end',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    def line(b):
        try:return json.loads(b)
        except json.JSONDecodeError:return None
    n=[x for l in (a.state/'v422-agent-window.jsonl').read_text().splitlines() if (x:=line(l)) is not None]
    ev,invalid=read_events(sorted(a.state.glob('events-*.jsonl')),ts(a.end))
    x=calculate(n,ev,ts(a.start),ts(a.end));x['invalid_queue_events']=invalid
    with a.out.open('x',encoding='utf-8') as f:json.dump(x,f,indent=2,sort_keys=True)
if __name__=='__main__':main()
