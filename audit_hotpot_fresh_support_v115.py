"""Compare frozen V114 models on disjoint, newly acquired validation pages."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from audit_hotpot_numeric_v113 import packet,tidy
from experiment_queue import atomic
from train_hotpot_support_pair_v114 import F,features,pack,pages


def run(a):
    t=time.process_time();torch.set_num_threads(a.threads)
    old=pages(a.prior)
    base=old['train']+old['validation']
    blocked={tidy(title) for r in base if (p:=packet(r)) is not None for title,_ in p[1]}
    questions={tidy(r['question']) for r in base}
    old_ids={r['id'] for r in base}
    new=pages(a.fresh)['validation']
    if len(new)!=400 or len({r['id'] for r in new})!=len(new) or any(r['id'] in old_ids for r in new):
        raise ValueError('wrong validation pages or overlap with previous question IDs')
    valid=[p for r in new if (p:=features(r,blocked,questions)) is not None]
    rows={}
    for s in (37,83):
        for arm in ('bridge','no-bridge'):
            k=f'v114-{s}-{arm}';root=a.queue/k
            rec=json.loads((root/'result.json').read_bytes())
            w=(root/'weights.npz').read_bytes()
            if sha256(w).hexdigest()!=rec['weights_sha256']:raise ValueError('frozen weights mismatch')
            net=nn.Sequential(nn.Linear(F,12),nn.Tanh(),nn.Linear(12,1)).eval()
            with np.load(root/'weights.npz',allow_pickle=False) as f:
                net.load_state_dict({n:torch.from_numpy(f[n]) for n in f.files},strict=True)
            x,m,y=pack(valid,arm)
            with torch.inference_mode():
                pred=net(x).squeeze(-1).masked_fill(~m,-1e9).argmax(-1)
                fixed=(x[:,:,0]+x[:,:,1]).masked_fill(~m,-1e9).argmax(-1)
            rows[k]=dict(exact_pairs=int(pred.eq(y).sum()), lexical_fixed=int(fixed.eq(y).sum()),
                         shortlist_oracle=int(y.ge(0).sum()), questions=len(valid),
                         weights_sha256=rec['weights_sha256'])
    atomic(a.out,dict(results=rows,raw_validation_rows=len(new),
         fresh_pages=json.loads((a.fresh/'page-receipt.json').read_bytes()),
         scope='sampled new validation questions, prior question IDs and normalized support titles excluded; not mathematics',
         cpu_seconds=time.process_time()-t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('prior','fresh','queue','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    run(p.parse_args())
