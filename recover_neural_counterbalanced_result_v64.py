"""Relink already-trained V64 artifacts written one directory deeper; never fit again."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from time import process_time

ROOT=Path('../vm-math-neural-state')
TRAINER_SHA='ec7bcd5ed8146dc68444bd2d8977d8cc057e39e8ea5a30dd91f5ea4da49fa374'


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def run(a):
    t=process_time();suffix=f'{a.arm}-{a.seed}'
    original='counterbalanced-final-goal-v64-fit-'+suffix
    out=ROOT/('counterbalanced-recovered-v64-fit-'+suffix)
    queue=json.loads((ROOT/'paired-lease/queue.json').read_text())
    q=queue[original]
    if q.get('status')!='failed' or q.get('exit')!=0:
        raise ValueError('expected original fit sealed with known path validation failure')
    source=ROOT/original/'result.json'
    if source.is_symlink() or not source.is_dir() or out.exists():raise ValueError('invalid artifact topology')
    receipt=source/'result.json';d=json.loads(receipt.read_text())
    cfg=d['config']
    if not (d['steps']==650 and d['starting_step']==0 and cfg['seed']==a.seed and cfg['arm']==a.arm and cfg['code_sha256']==TRAINER_SHA
         and d['history'][-1]['step']==650 and d['cpu_seconds']>0 and d['wall_seconds']>0):
        raise ValueError('unsealed or mismatched trained state')
    artifact_keys={'weights.npz':'weights_sha256','resume.pt':'native_sha256','optimizer.npz':'optimizer_sha256'}
    for name,key in artifact_keys.items():
        f=source/name
        if f.is_symlink() or not f.is_file() or not 0<f.stat().st_size<2_000_000 or digest(f)!=d[key]:
            raise ValueError(f'mismatched artifact {name}')
    out.mkdir(parents=True,exist_ok=False)
    for name in artifact_keys:
        os.link(source/name,out/name)
        if digest(out/name)!=d[artifact_keys[name]]:raise ValueError('hardlink readback differs')
    clean=dict(d,training_receipt_cpu_seconds=d['cpu_seconds'],training_receipt_wall_seconds=d['wall_seconds'],
               training_receipt_sha256=digest(receipt),source_failed_job=original,
               cpu_seconds=process_time()-t)
    from experiment_queue import atomic
    atomic(out/'result.json',clean)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--arm',choices=('active','detached'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
