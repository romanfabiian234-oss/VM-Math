"""Stop an owned training subprocess after a complete 500-step file, then resume."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter,sleep

import numpy as np

from tasks import SPLITS,panel
from vmmath import parse,features,predict,load_model


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def train(path,*extra):
    return [sys.executable,'train.py','--out',str(path),*extra]


def read_step(path):
    with np.load(path,allow_pickle=False) as a:
        return json.loads(str(a['meta']))['step']


def run():
    env={**os.environ,'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    start=perf_counter()
    with tempfile.TemporaryDirectory(prefix='vm-math-resume-') as folder:
        folder=Path(folder)
        partial=folder/'resumable.npz'
        official=Path('checkpoints/recurrent.npz')
        seen=0
        with subprocess.Popen(train(partial,'--steps','1500'),env=env,
                              stdout=subprocess.DEVNULL,stderr=subprocess.PIPE) as child:
            try:
                deadline=perf_counter()+6
                while perf_counter()<deadline and child.poll() is None:
                    if partial.is_file():
                        seen=read_step(partial)
                        if seen==500:
                            child.terminate()
                            break
                    sleep(.005)
                code=child.wait(timeout=3)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=3)
        interrupted=perf_counter()-start
        if seen!=500 or code!=-15 or read_step(partial)!=500:
            raise RuntimeError(f'interruption not observed at the intended checkpoint: {seen}, {code}')
        resume_start=perf_counter()
        resumed=subprocess.run(train(partial,'--steps','1500','--resume'),env=env,
                               timeout=10,check=True,capture_output=True,text=True)
        metrics=json.loads(resumed.stdout)
        assert metrics['from_step']==500 and read_step(partial)==1500
        r=load_model(partial)
        b=load_model(official)
        counts={}
        for name in list(SPLITS)[1:]:
            rows=list(panel(name))
            x=np.stack([features(t,b[1]['style']) for case in rows for t,_ in parse(case.prompt)[1]])
            before=predict(b[0],x,b[1]['depth'])[0]
            after=predict(r[0],x,r[1]['depth'])[0]
            i=0
            equal=0
            for case in rows:
                n=len(case.labels)
                equal+=int(np.array_equal(before[i:i+n],after[i:i+n]))
                i+=n
            counts[name]={"same_program":equal,"problems":len(rows)}
        return {"numpy":np.__version__,"observed_checkpoint":seen,"signal_return":code,
                "stopped_after_seconds":interrupted,"resumed_from":metrics['from_step'],
                "resumed_to":metrics['to_step'],"replay_sha256":digest(partial),
                "published_sha256":digest(official),"equal_bytes":digest(partial)==digest(official),
                "matched_programs_on_frozen_panels":counts,
                "resume_training_wall_seconds":metrics['wall_seconds'],
                "resume_cpu_seconds":metrics['cpu_seconds'],
                "resume_peak_rss_mib":metrics['peak_rss_mib_linux'],
                "resume_and_validation_seconds":perf_counter()-resume_start}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    print(json.dumps(run(),indent=2))
