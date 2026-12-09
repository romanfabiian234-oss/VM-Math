"""Select reviewed VM-Math experiments from validated results; never execute receipts."""
import math
from pathlib import Path

def admit(catalog, registry, states, jobs, read, checksum, *, target=2, dispositions=None):
    selected={d['series'] for d in registry}
    lanes={d['lane'] for d in registry if any(
        states.get(j['id'],{}).get('status','pending') in {'pending','running'} for j in d['jobs'])}
    room=max(0,target-sum(v['status'] in {'pending','running'} for v in states.values()))
    decisions=[]
    def value(key,path):
        result=read(Path(jobs[key]['expected']))
        for field in path.split('.'):
            result=result[field]
        if type(result) not in (int,float) or not math.isfinite(result):
            raise ValueError('invalid numerical evidence')
        return result
    def record(sid, value):
        if dispositions is not None:
            dispositions[sid]=value
    for item in sorted(catalog['series'],key=lambda x:(-x['priority'],x['id'])):
        sid,lane=item['id'],item['lane']
        if sid in selected:
            record(sid,'already_admitted')
            continue
        if lane in lanes:
            record(sid,'lane_busy')
            continue
        needs=item['after']
        failed=item.get('terminal_failure')
        if failed is not None:
            if (not isinstance(failed,dict) or set(failed)!={'job','exit'} or
                failed['job'] not in jobs or failed['job'] in needs or
                type(failed['exit']) is not int or not 1<=failed['exit']<=255):
                raise ValueError('terminal failure trigger must name one separate known job and exit')
            st=states.get(failed['job'],{})
            if st.get('status')!='failed' or st.get('exit')!=failed['exit']:
                record(sid,'terminal_failure_not_matched')
                continue
            if any(failed['job'] in j.get('needs',[]) for j in item['jobs']):
                raise ValueError('fallback cannot require a failed job as successful input')
        statuses={states.get(k,{}).get('status','unregistered') for k in needs}
        if (not needs and failed is None) or (needs and statuses!={'complete'}):
            if statuses & {'failed','skipped'}:
                record(sid,'prerequisite_terminal')
            elif 'unregistered' in statuses:
                record(sid,'prerequisite_unregistered')
            else:
                record(sid,'prerequisite_pending')
            continue
        if not room:
            record(sid,'backlog_full')
            continue
        evidence=([dict(kind='terminal_failure',job=failed['job'],exit=failed['exit'],passed=True)] if failed else [])
        try:
            for check in item['checks']:
                left,path=check['left']
                if left not in needs or path.split('.')[0] not in jobs[left]['keys']:
                    raise ValueError('undeclared evidence')
                actual=value(left,path)
                if 'right' in check:
                    right,rpath=check['right']
                    if right not in needs or rpath.split('.')[0] not in jobs[right]['keys']:
                        raise ValueError('undeclared comparison')
                    actual-=value(right,rpath)
                evidence.append(dict(value=actual,passed=actual>=check['minimum'],
                                     receipt=checksum(read(Path(jobs[left]['expected'])))))
        except (KeyError,ValueError,OSError,TypeError):
            record(sid,'receipt_unavailable')
            continue  # corrupt or unavailable evidence is not negative evidence
        if not evidence or all(e['passed'] for e in evidence)!=item['accept_pass']:
            record(sid,'threshold_not_met')
            continue
        if not item['jobs']:
            raise ValueError('empty experiment series')
        decisions.append(dict(series=sid,lane=lane,evidence=evidence, jobs=item['jobs'],
                              hypothesis=item['hypothesis']))
        room-=len(item['jobs'])
        record(sid,'admitted_this_scan')
        selected.add(sid)
        lanes.add(lane)
    return decisions
