"""Evaluate frozen search winners on the secondary DEV comparison, not the failed holdout."""
import argparse
from pathlib import Path
from experiment_queue import atomic,read
from optuna_scale_study_v137 import labels,features,verified,model,score,sha,PIN,TEST_PIN
import torch

def main(a):
    torch.set_num_threads(a.threads)
    training=labels(verified(a.source/'train.json',PIN['train']))
    dev=labels(verified(a.source/'dev.json',PIN['dev']))
    seen={q for q,_,_ in training};table={k for _,_,k in training}
    subset=[r for r in dev if r[0] not in seen and r[2] not in table]
    excluded=seen|{q for q,_,_ in dev};used=table|{k for _,_,k in dev}
    test=[r for r in labels(verified(a.source/'test_gold.json',TEST_PIN)) if r[0] not in excluded and r[2] not in used]
    counts={str(i):sum(x[1]==i for x in test) for i in (0,1)}
    x,y=features(subset)
    info={}
    for arm in ('random','tpe'):
        root=a.state/f'v137-optuna-{arm}'
        first=read(root/'wave1.json');last=read(root/'wave2.json')
        best=last['best'];p=root/f"best-{best['slot']}.pt"
        if sha(p)!=best['weights_sha256'] or last['restored_trials']!=6 or last['complete_trials']!=12:
            raise ValueError('frozen weights or trial budget mismatch')
        net=model(best['params']).eval();net.load_state_dict(torch.load(p,weights_only=True))
        info[arm]=dict(dev=score(net,x,y),tuning=best['score'],best=best,
            restored=last['restored_trials'],trials=last['complete_trials'],optuna_completed=last['study_complete'],
            cpu_seconds=first['cpu_seconds']+last['cpu_seconds'],
            process_wall_seconds=sum(j['wall_seconds']+j['import_seconds'] for j in (first,last)))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=info,choose_tpe=0,held_rows=len(subset),strict_test_eligible=counts,
       scope='secondary original DEV was used in prior research but not fit/search for these weights; no alteration of failed strict held gate'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','state','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    main(p.parse_args())
