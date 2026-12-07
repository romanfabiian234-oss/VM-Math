"""Official proof-only panels, with direct refusal and contradiction logging."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
import zipfile
from pronto_horn import run as horn
from pronto_horn_probe import PANELS,SHA,SOURCE,REF
from pronto_sat import prove

NEW=('1hop_OrElim_3proofwidth_random_noadj.json','1hop_OOD_OrElim_3proofwidth_random_noadj.json',
     '2hop_OOD_ModusPonens_random_noadj.json','2hop_OOD_AndElim_3proofwidth_random_noadj.json',
     '2hop_OOD_AndIntro_3proofwidth_random_noadj.json')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if sha256(a.archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('wrong archive')
    started,cpu=perf_counter(),process_time()
    out={}
    with zipfile.ZipFile(a.archive) as z:
        for name in PANELS+NEW:
            raw=z.read(name)
            d=json.loads(raw)
            if len(d)!=100:
                raise ValueError('incomplete panel')
            counts=Counter(n=0,decisions=0,horn_proofs=0)
            reasons=Counter()
            for key in sorted(d):
                view=d[key]['test_example']
                context,query=view['question'],view['query']
                b=prove(context,query)
                counts['n']+=1
                counts[b.status]+=1
                counts['decisions']+=b.decisions
                counts['horn_proofs']+=horn(context,query).status=='proved'
                if b.status!='proved':
                    reasons[b.reasons]+=1
            out[name]=dict(data_sha256=sha256(raw).hexdigest(),counts=dict(counts),reasons=dict(reasons))
    a.out.write_text(json.dumps(dict(source=SOURCE,revision=REF,archive_sha256=SHA,panels=out,
                    wall_s=perf_counter()-started,cpu_s=process_time()-cpu,
                    peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                    indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    main()
