"""Report an isolated syntax expansion, with the inspected rows removed."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
import zipfile
from pronto_horn_probe import SHA,REF,SOURCE
from pronto_models import classify
from pronto_oxford import parse_ground
from pronto_sat import prove

FIRST=(
 '1hop_ProofsOnly_random_noadj.json','1hop_AndElim_random_noadj.json','1hop_AndIntro_random_noadj.json',
 '1hop_ProofByContra_random_noadj.json','1hop_OOD_ProofByContra_random_noadj.json',
 '1hop_OrElim_3proofwidth_random_noadj.json','2hop_OOD_ModusPonens_random_noadj.json',
)
DIAG={
 '2hop_Composed_4ruletypes_random_noadj.json':{'example100','example14'},
 '2hop_OOD_Composed_4ruletypes_random_noadj.json':{'example12','example24'},
 '4hop_Composed_random_noadj.json':{'example11','example71'},
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    t,cpu=perf_counter(),process_time()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('wrong archive')
    data={}
    clean=Counter()
    full=Counter()
    with zipfile.ZipFile(a.archive) as z:
        for member in sorted(z.namelist()):
            if not member.endswith('.json') or '/' in member:
                continue
            if z.getinfo(member).file_size>2_000_000:
                raise ValueError('panel exceeds cap')
            raw=z.read(member)
            d=json.loads(raw)
            excluded=DIAG.get(member,set())|({next(iter(d))} if member in FIRST else set())
            stats=Counter()
            reasons=Counter()
            for key in sorted(d):
                view=d[key]['test_example']
                c,q=view['question'],view['query']
                p=prove(c,q,ground_parser=parse_ground)
                st,n=classify(c,q,ground_parser=parse_ground)
                d1=Counter(rows=1)
                d1[p.status]+=1
                if n is not None:
                    d1['verified']+=1
                    d1['agreement']+=p.status==st
                if p.status!='proved':
                    reasons[p.reasons or p.status]+=1
                stats.update(d1)
                full.update(d1)
                if key not in excluded:
                    clean.update(d1)
            data[member]=dict(counts=dict(stats),reasons=dict(reasons),data_sha256=sha256(raw).hexdigest(),
                              diagnostic_keys=sorted(excluded))
    result=dict(source=SOURCE,revision=REF,archive_sha256=SHA,totals=dict(full),without_diagnostics=dict(clean),
                panels=data,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    a.out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    assert full['verified']==full['agreement']


if __name__=='__main__':
    main()
