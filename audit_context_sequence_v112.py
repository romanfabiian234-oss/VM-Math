"""Replay frozen V112 on new seeds of its own generator (diagnostic, not blind)."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

import torch

from experiment_queue import atomic
from neural_context_sequence_v112 import evaluate,hash_file
from vm_context_group_data_v112 import batch

p=ArgumentParser(description=__doc__)
p.add_argument('--queue',required=True,type=Path)
p.add_argument('--out',required=True,type=Path)
p.add_argument('--threads',type=int,choices=(1,),required=True)
a=p.parse_args()
torch.set_num_threads(a.threads)
a.out.mkdir(parents=True,exist_ok=True)
panel=a.out/'fresh-synthetic.json'
rows=[r for step in range(1,5) for r in batch(419,step,24)]
atomic(panel,{'items':rows})
seal=sha256(panel.read_bytes()).hexdigest()
result={}
for seed in (37,83):
    for arm in ('ordered','scrambled'):
        job=f'v112-{seed}-{arm}'
        root=a.out/job
        root.mkdir(exist_ok=True)
        for f in ('weights.npz','fit.json'):
            copy2(a.queue/job/f,root/f)
        out=root/'blind.json'
        if not out.exists():
            evaluate(SimpleNamespace(panel=panel,seal=seal,out=root,arm=arm))
        rec=json.loads(out.read_bytes())
        if rec['fixture_sha256']!=seal or rec['fit_sha256']!=hash_file(root/'fit.json'):
            raise ValueError('stale synthetic diagnostic receipt')
        result[job]=rec['metrics']
atomic(a.out/'result.json',dict(metrics=result,fixture_sha256=seal,
    scope='unseen draws from same synthetic TRAIN generator, not independent natural text'))
