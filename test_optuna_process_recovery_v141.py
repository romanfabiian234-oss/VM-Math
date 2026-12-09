"""Use real model updates and kill a sandboxed duplicate validation study."""
import argparse,os
from pathlib import Path
import subprocess,sys,tempfile,time
from experiment_queue import atomic,read

def verify(a):
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='vm-math-optuna-recovery-') as tmp:
        d=Path(tmp)
        args=[sys.executable,'optuna_scale_study_v137.py','--source',str(a.source),
              '--dep',str(a.dep),'--arm','tpe','--limit','6','--threads',str(a.threads),'--out',str(d/'wave.json')]
        with (d/'worker.log').open('w') as log:
            p=subprocess.Popen(args,stdout=log,stderr=log)
            end=time.monotonic()+45
            observed=False
            while p.poll() is None and time.monotonic()<end:
                if (d/'inflight.pt').exists():observed=True;break
                time.sleep(.001)
            if p.poll() is None:p.kill()
            ret=p.wait(timeout=5)
        if not observed or ret!=-9 or (d/'trial-0.json').exists():
            raise ValueError('first active trial not interrupted as intended')
        start=time.monotonic()
        subprocess.run(args+['--resume'],check=True,timeout=50,stdout=subprocess.DEVNULL)
        recovered=read(d/'wave.json')
        first=read(d/'trial-0.json')
        if recovered['complete_trials']!=6 or recovered['study_complete']!=6 or first['restored_at_step']<=0:
            raise ValueError('trial was not restored from a real checkpoint')
        atomic(a.out,dict(killed_return=ret,resumed_step=first['restored_at_step'],
              completed_study_trials=recovered['study_complete'],completed_unique_slots=recovered['complete_trials'],
              post_restart_wall_s=time.monotonic()-start,
              scope='deliberate real child-process interruption of a duplicate smoke study, not counted in scientific comparison'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out','dep'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    verify(p.parse_args())
