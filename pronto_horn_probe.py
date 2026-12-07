"""No weights or exemplars: verify the official proof-only question panels."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
import zipfile

from pronto_horn import run

SOURCE='https://github.com/asaparov/prontoqa'
REF='0a6412b6fddf46324a1cb96e066dd7b3d89b87d6'
SHA='0becba04e1e1eb80593709c6a3db2a46badd5587a29587ffaeb68ed5068c9de9'
PANELS=(
 '1hop_ProofsOnly_random_noadj.json','1hop_ProofsOnly_5testhops_random_noadj.json',
 '3hop_ProofsOnly_random_noadj.json','4hop_ProofsOnly_random_noadj.json',
 '1hop_AndElim_random_noadj.json','2hop_AndElim_3testhops_random_noadj.json',
 '1hop_AndIntro_random_noadj.json','3hop_AndIntro_random_noadj.json',
 '1hop_ProofByContra_random_noadj.json','1hop_OOD_ProofByContra_random_noadj.json',
)


def rows(archive):
    if sha256(archive.read_bytes()).hexdigest()!=SHA:
        raise ValueError('wrong archive bytes')
    with zipfile.ZipFile(archive) as z:
        for name in PANELS:
            raw=z.read(name)
            data=json.loads(raw)
            if len(data)!=100:
                raise ValueError('incomplete panel')
            yield name,sha256(raw).hexdigest(),tuple((data[k]['test_example']['question'],
                                                     data[k]['test_example']['query']) for k in sorted(data))


def audit(archive,out):
    t,cpu=perf_counter(),process_time()
    results={}
    for filename,digest,data in rows(archive):
        counts=Counter()
        depths=Counter()
        rejects=Counter()
        for context,goal in data:
            a=run(context,goal)
            counts['n']+=1
            counts[a.status]+=1
            if a.status=='proved':
                depths[str(a.depth)]+=1
                counts['at_most_one_step']+=a.depth<=1
            else:
                rejects[a.reason or a.status]+=1
        results[filename]=dict(sha256=digest,counts=dict(counts),depth=dict(depths),reasons=dict(rejects))
    result=dict(source=SOURCE,revision=REF,archive_sha256=SHA,panels=results,
                wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    audit(a.archive,a.out)
