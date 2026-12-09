"""Select reviewed VM-Math experiments from validated results; never execute receipts."""
import math
from pathlib import Path

def admit(catalog, registry, states, jobs, read, checksum, *, target=2):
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
    for item in sorted(catalog['series'],key=lambda x:(-x['priority'],x['id'])):
        if not room:
            break
        sid,lane=item['id'],item['lane']
        if sid in selected or lane in lanes:
            continue
        needs=item['after']
        if not needs or not all(states.get(k,{}).get('status')=='complete' for k in needs):
            continue
        evidence=[]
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
            continue  # corrupt or unavailable evidence is not negative evidence
        if not evidence or all(e['passed'] for e in evidence)!=item['accept_pass']:
            continue
        if not item['jobs']:
            raise ValueError('empty experiment series')
        decisions.append(dict(series=sid,lane=lane,evidence=evidence, jobs=item['jobs'],
                              hypothesis=item['hypothesis']))
        room-=len(item['jobs'])
        selected.add(sid)
        lanes.add(lane)
    return decisions
