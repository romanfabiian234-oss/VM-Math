"""Run an independent proof check and falsification controls, not training."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time
import zipfile
from pronto_horn_probe import SHA,REF,SOURCE
from pronto_horn import run as horn
from pronto_sat import prove
from pronto_models import classify


def controls(seed,count):
    r=random.Random(seed)
    names=('Ada','Belle','Chen','Dora','Finn','Hugo')
    labels=('grepus','brompus','snerpus','nepus','vortus','dapus','glap','sol','tarp','lan','orl','pem')
    for n in range(count):
        a,b=r.sample(names,2)
        v,w,x=r.sample(labels,3)
        if n%6==0:
            why=f'{a} is a {v}. Every {v} is a {w}.'
            q=f'Prove: {a} is not a {w}.'
            verdict='refuted'
        elif n%6==1:
            why=f'{a} is a {v}. Every {v} is a {w}. {b} is a {x}.'
            q=f'Prove: {b} is a {w}.'
            verdict='undetermined'
        elif n%6==2:
            why=f'{a} is a {v} or a {w}. {a} is not a {v}. {a} is not a {w}.'
            q=f'Prove: {b} is a {x}.'
            verdict='inconsistent'
        elif n%6==3:
            why=f'{a} is a {v}. {b} is a {x}. Every {w} is a {v}.'
            q=f'Prove: {a} is a {w}.'
            verdict='undetermined'
        elif n%6==4:
            why=f'{a} is not a {v}. Every {w} is a {v}.'
            q=f'Prove: {a} is not a {w}.'
            verdict='proved'
        else:
            why=f'{a} is not a {v} and a {w} or a {x}.'
            q=f'Prove: {a} is a {x}.'
            verdict='unsupported'
        yield why,q,verdict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('wrong archive')
    t,cpu=perf_counter(),process_time()
    data={}
    with zipfile.ZipFile(a.archive) as z:
        for member in sorted(z.namelist()):
            if not member.endswith('.json') or '/' in member:
                continue
            imp=z.getinfo(member)
            if imp.file_size>2_000_000:
                raise ValueError('uncompressed panel exceeds cap')
            raw=z.read(member)
            dataset=json.loads(raw)
            r=Counter(n=0,independent_checked=0,independent_matches=0,horn_proved=0)
            reasons=Counter()
            for key in sorted(dataset):
                v=dataset[key]['test_example']
                context,question=v['question'],v['query']
                result=prove(context,question)
                status,n=classify(context,question)
                r['n']+=1
                r[result.status]+=1
                r['horn_proved']+=horn(context,question).status=='proved'
                if result.status!='proved':
                    reasons[result.reasons]+=1
                if n is not None:
                    r['independent_checked']+=1
                    r['independent_matches']+=status==result.status
            data[member]=dict(counts=dict(r),reasons=dict(reasons),sha256=sha256(raw).hexdigest())
    control=Counter(cases=0,truth_table=0,sat=0)
    for body,q,want in controls(891783811,720):
        s=prove(body,q).status
        t2,_=classify(body,q)
        control['cases']+=1
        control['truth_table']+=t2==want
        control['sat']+=s==want
    a.out.write_text(json.dumps(dict(source=SOURCE,revision=REF,archive_sha256=SHA,panels=data,
                          negative_controls=dict(control),wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                          peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                          sort_keys=True,indent=2)+'\n')
    assert control['cases']==control['truth_table']==control['sat']
    assert all(v['counts']['independent_checked']==v['counts']['independent_matches'] for v in data.values())


if __name__=='__main__':
    main()
