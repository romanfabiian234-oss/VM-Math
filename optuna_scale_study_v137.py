"""One queue job per study wave; compare equal-budget random and Optuna search."""
import argparse,hashlib,itertools,json,random,sys,time
from pathlib import Path
import torch
from torch import nn
from audit_tat_evidence_v120 import PIN
from experiment_queue import atomic,read
from learned_arithmetic_chain import save
from scale_specialist_v133 import labels,features,metrics,WIDTH

CHOICES={'width':[8,12,20,28], 'rate':[.001,.003,.007,.015], 'decay':[0.,.005,.035],
         'percent_weight':[.55,1.,1.65,2.5]}
ITER=115
CHECK=23
N=12
STARTUP=4
TEST_PIN='c4d08418359c1d76468dec420ee748a37f48c06b63cb8ec2766f19d5d314b597'

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def verified(path,seal):
    if sha(path)!=seal:raise ValueError('dataset digest mismatch')
    return json.loads(path.read_text(),parse_float=str)
def dataset(path):
    data=labels(verified(path/'train.json',PIN['train']))
    dev=lambda x:int(x[2][:8],16)%5==0
    fit=[r for r in data if not dev(r)]; deny={x[0] for x in fit}
    tune=[r for r in data if dev(r) and r[0] not in deny]
    if min(len(fit),len(tune))<100:raise ValueError('inadequate source')
    return (*features(fit),*features(tune),len(fit),len(tune))

def random_params(slot):
    space=list(itertools.product(*CHOICES.values()))
    ix=random.Random(701).sample(range(len(space)),N)
    return dict(zip(CHOICES,space[ix[slot]]))

def model(p):
    return nn.Sequential(nn.Linear(WIDTH,p['width']),nn.Tanh(),nn.Linear(p['width'],1))

def score(net,x,y):
    with torch.inference_mode(): return metrics(net(x).squeeze(-1)>0,y)

def reconcile(study,directory):
    """A job is exclusively leased; no old RUNNING trial may be treated as live."""
    import optuna
    for t in study.get_trials(states=[optuna.trial.TrialState.RUNNING],deepcopy=False):
        slot=t.user_attrs.get('slot')
        report=directory/f'trial-{slot}.json'
        if type(slot) is int and report.exists():
            trial=read(report)
            if trial['params']==t.params:
                study.tell(t.number,trial['score']['balanced_accuracy']);continue
        study.tell(t.number,state=optuna.trial.TrialState.FAIL)

def fit_trial(params,slot,directory,x,y,u,v,identity):
    torch.manual_seed(440+slot)
    net=model(params)
    opt=torch.optim.AdamW(net.parameters(),lr=params['rate'],weight_decay=params['decay'])
    progress=directory/'inflight.pt'; start=0
    tag=dict(slot=slot,params=params,identity=identity)
    if progress.exists():
        xstate=torch.load(progress,weights_only=True)
        if xstate['tag']==tag:
            net.load_state_dict(xstate['weights']);opt.load_state_dict(xstate['optim'])
            start=xstate['step']
    for i in range(start+1,ITER+1):
        ix=torch.randint(len(x),(48,),generator=torch.Generator().manual_seed(90000+slot*1000+i))
        loss=nn.functional.binary_cross_entropy_with_logits(net(x[ix]).squeeze(-1),y[ix],
            pos_weight=torch.tensor(params['percent_weight']))
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if i%CHECK==0:save(progress,dict(tag=tag,step=i,weights=net.state_dict(),optim=opt.state_dict()))
    return net,score(net.eval(),u,v),start

def search(a):
    torch.set_num_threads(a.threads)
    import_start=time.perf_counter()
    study=None
    if a.arm=='tpe':
        if a.dep:
            sys.path.append(str(a.dep))
        import optuna
        if optuna.__version__!='4.6.0':raise ValueError('wrong Optuna version')
        optuna.logging.set_verbosity(optuna.logging.WARNING)
    import_s=time.perf_counter()-import_start
    t=time.monotonic();cpu=time.process_time()
    x,y,u,v,fit,tune=dataset(a.source)
    d=a.out.parent;d.mkdir(parents=True,exist_ok=True)
    identity=dict(code=sha(Path(__file__)),data=PIN['train'],arm=a.arm,version=1)
    control=d/'resume.json'
    if control.exists() and read(control)!=identity:raise ValueError('study contract changed')
    atomic(control,identity)
    storage_s=0.
    if a.arm=='tpe':
        setup=time.perf_counter()
        study=optuna.create_study(storage='sqlite:///'+str((d/'study.sqlite3').resolve()),
            study_name='vm137-scale',direction='maximize',load_if_exists=True)
        reconcile(study,d)
        storage_s=time.perf_counter()-setup
    restored=0;new=0
    opened=len(list(d.glob('trial-*.json')))
    if a.limit==12 and opened<6:raise ValueError('missing first leased wave')
    for slot in range(a.limit):
        receipt=d/f'trial-{slot}.json'
        if receipt.exists():continue
        pending=d/'pending.json'
        plan=read(pending) if pending.exists() else {}
        prior=plan.get('params') if plan.get('slot')==slot else None
        tr=None
        if study:
            study.sampler=optuna.samplers.TPESampler(seed=1400+slot,n_startup_trials=STARTUP)
            if prior or slot<STARTUP:
                study.enqueue_trial(prior or random_params(slot))
            tr=study.ask()
            tr.set_user_attr('slot',slot)
            params={k:tr.suggest_categorical(k,opts) for k,opts in CHOICES.items()}
        else:
            params=prior or random_params(slot)
        atomic(pending,dict(slot=slot,params=params))
        trial_start=time.perf_counter()
        net,measures,used=fit_trial(params,slot,d,x,y,u,v,identity)
        restored+=int(used>0)
        past=[read(p) for p in d.glob('trial-*.json')]
        snapshot=d/f'best-{slot}.pt'
        if not past or measures['balanced_accuracy']>max(r['score']['balanced_accuracy'] for r in past):
            save(snapshot,net.state_dict())
        rec=dict(slot=slot,params=params,score=measures,steps=ITER,restored_at_step=used,
                 trial_wall_s=time.perf_counter()-trial_start)
        if snapshot.exists():rec['weights_sha256']=sha(snapshot)
        atomic(receipt,rec)
        if study:study.tell(tr,measures['balanced_accuracy'])
        pending.unlink(missing_ok=True)
        (d/'inflight.pt').unlink(missing_ok=True)
        new+=1
    ledger=[read(d/f'trial-{i}.json') for i in range(a.limit)]
    best=max(ledger,key=lambda r:r['score']['balanced_accuracy'])
    checkpoint=d/f"best-{best['slot']}.pt"
    if sha(checkpoint)!=best['weights_sha256']:raise ValueError('selection weights missing or changed')
    measured=dict(arm=a.arm,restored_trials=opened,resumed_inflight=restored,new_trials=new,
       complete_trials=len(ledger),best=best,fit_rows=fit,tune_rows=tune,import_seconds=import_s,
       storage_open_seconds=storage_s,wall_seconds=time.monotonic()-t,cpu_seconds=time.process_time()-cpu,
       optuna_version='4.6.0' if study else None,study_complete=sum(z.state.name=='COMPLETE' for z in study.trials) if study else None)
    atomic(a.out,measured)

def compare(a):
    torch.set_num_threads(a.threads)
    tr=verified(a.source/'train.json',PIN['train']); dev=verified(a.source/'dev.json',PIN['dev'])
    denied={q for q,_,_ in labels(tr+dev)}; tables={r[2] for r in labels(tr+dev)}
    panel=[r for r in labels(verified(a.source/'test_gold.json',TEST_PIN)) if r[0] not in denied and r[2] not in tables]
    counts={str(i):sum(r[1]==i for r in panel) for i in (0,1)}
    if min(counts.values())<20:raise ValueError('insufficient held scale labels')
    x,y=features(panel)
    answer={}
    st=a.state
    for arm in ('random','tpe'):
        d=st/f'v137-optuna-{arm}'
        first=read(d/'wave1.json'); final=read(d/'wave2.json')
        p=d/f"best-{final['best']['slot']}.pt"
        if final['complete_trials']!=N or final['restored_trials']!=6:raise ValueError('wrong compute budget or missing resume')
        if sha(p)!=final['best']['weights_sha256']:raise ValueError('wrong winning weights')
        net=model(final['best']['params']).eval();net.load_state_dict(torch.load(p,weights_only=True))
        answer[arm]=dict(held=score(net,x,y),tune=final['best']['score'],
          cpu_s=first['cpu_seconds']+final['cpu_seconds'],
          wall_with_startup_s=sum(w['wall_seconds']+w['import_seconds'] for w in (first,final)),
          trials=N,best=final['best'],completed_optuna=final['study_complete'])
    delta=answer['tpe']['held']['balanced_accuracy']-answer['random']['held']['balanced_accuracy']
    atomic(a.out,dict(results=answer,margin=delta,
        choose_tpe=int(delta>=.015 and answer['tpe']['cpu_s']<=1.3*answer['random']['cpu_s']),
        held_rows=len(panel),table_groups=len({r[2] for r in panel}),classes=counts))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--state',type=Path);p.add_argument('--dep',type=Path)
    p.add_argument('--arm',choices=('random','tpe','compare'),required=True)
    p.add_argument('--threads',choices=(1,),type=int,required=True)
    p.add_argument('--limit',type=int,choices=(6,12));p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    if a.arm=='compare':
        a.out.parent.mkdir(parents=True,exist_ok=True);compare(a)
    else:search(a)
