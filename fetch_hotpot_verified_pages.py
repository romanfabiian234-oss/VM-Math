"""Retrieve only the recorded public source pages and verify byte identity."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request,urlopen

p=ArgumentParser(description=__doc__)
p.add_argument('receipt',type=Path)
p.add_argument('out',type=Path)
a=p.parse_args()
records=json.loads(a.receipt.read_bytes())
a.out.mkdir(parents=True,exist_ok=True)
for r in records:
    if 'failure' in r:
        continue
    s,off,n=r['split'],r['offset'],r['rows']
    if s not in ('train','validation') or not 0<=off<=100000 or not 1<=n<=100:
        raise ValueError('invalid sample location')
    name=a.out/f'{s}-{off}.json'
    if name.exists():
        raw=name.read_bytes()
    else:
        qs=urlencode(dict(dataset='hotpotqa/hotpot_qa',config='distractor',split=s,offset=off,length=n))
        req=Request('https://datasets-server.huggingface.co/rows?'+qs,headers={'User-Agent':'VM-Math source replay'})
        with urlopen(req,timeout=20) as reply:
            raw=reply.read(4_000_001)
        if len(raw)>4_000_000:
            raise ValueError('unexpected source response size')
    if sha256(raw).hexdigest()!=r['sha256']:
        raise ValueError(f'public service bytes changed: {s}/{off}')
    if not name.exists():
        temp=name.with_suffix('.tmp')
        temp.write_bytes(raw)
        temp.replace(name)
(a.out/'page-receipt.json').write_bytes(a.receipt.read_bytes())
