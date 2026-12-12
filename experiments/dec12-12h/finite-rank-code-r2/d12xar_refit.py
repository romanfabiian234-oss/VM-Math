"""Standalone refit adapter. Keep immutable study sources beside this file.

Run stages in separate Python processes for fresh deterministic thread setup.
Any refit has a *new* report lineage. Source, corpus and model-tensor checks
remain active. No original research files are required. Never deserialize
pickle, fetch a corpus or launch another process here.
"""
import argparse,json
from pathlib import Path
import d12xar_nested_tilt as N
import d12xar_terminal_reach as E
import d12xar_context_archive_v2 as A
K=N.K;D=N.D;S=N.S;F=N.F;H=N.H;C=N.C;U=N.U;J=H.J;torch=H.torch
load=K.load;SEEDS=K.SEEDS
STAGES={'context-cv2':H,'context-archive-v2':A,'terminal-source':D,
        'terminal-kernel':K,'terminal-shape':S,'terminal-reach':E,'nested-features':F,'nested-tilt':N}
def path(d,k):return d/('d12xar-'+k+'.json')
def source(m):return H.digest(Path(m.__file__))
def verify(folder,key):
    receipt=json.loads((folder/'refit-receipts.json').read_bytes())
    p=path(folder,key)
    if H.digest(p)!=receipt[key]:raise ValueError('refit report changed: '+key)
    r=json.loads(p.read_bytes())
    if r['source_sha']!=source(STAGES[key]):raise ValueError('stage source changed: '+key)
    return r
# Explicit refit chart loader. The original sources require a fixed
# timestamped receipt hash; new jobs must use their own recorded receipts.
def frozen_chart(folder,k,held):
    key='d12xar-context-cv2'
    meta=verify(folder,'context-cv2')['artifacts'];name=key+f'-f{k}'
    old=load(folder,name+'-base',meta)
    reference=load(folder,name+'-decisions',meta)['base']
    features=C.primary([(t,None,x,None,None)for t,p,x,y,h in held],None,supervised=False)
    nets=[]
    for i,seed in enumerate(SEEDS):
        net=C.init(features,'detach',seed);net.load_state_dict({a[2:]:torch.from_numpy(b)for a,b in old.items()if a.startswith(str(i)+'_')},strict=True)
        nets.append(net.eval())
    g=dict(typed=[torch.from_numpy(old[f'geometry_{j}'])for j in range(4)])
    bank=H.heterogeneous([(r[0],r[2])for r in held],g,old['edge'],nets)
    z=bank['primary']
    for j,textscores in enumerate([bank[str(s)]for s in SEEDS]+[z]):
        for i,(r,a)in enumerate(zip(held,textscores,strict=True)):
            q,y=U.decode(r[2],a[None,:])
            assert tuple(reference[j,i,3:].tolist())==q
    return bank


def recover(d,k):
    ref=verify(d,'terminal-kernel');name='d12xar-terminal-kernel-f'+str(k)
    return K.load(d,name,{name:ref['states'][str(k)]}),ref['folds'][k]
def configure(d,name):
    if not __debug__:raise RuntimeError('assertions are required')
    if name in ('terminal-kernel','terminal-shape','terminal-reach','nested-features','nested-tilt'):
        prior=verify(d,'context-cv2')
        for module in (J,J.D,H.R,H.R.D,H.R.D.C,H.R.D.C.Q,H.R.D.E,H.B,H.U,H.W,H.C,H.P):
            if source(module)!=prior['source_hashes'][module.__name__]:raise ValueError(module.__name__)
        K.baseline=lambda folder,k,held:frozen_chart(folder,k,held)['primary']
        N.frozen_chart=frozen_chart
        S.recover=recover
    if name=='nested-tilt':
        verify(d,'nested-features')
        N.LOCK=H.digest(path(d,'nested-features'))
def stage(d,src,name):
    record=d/'refit-receipts.json'
    previous=json.loads(record.read_bytes())if record.exists()else {}
    if list(previous)!=list(STAGES)[:list(STAGES).index(name)]:raise ValueError('run stages once in order, starting with an empty directory')
    for stem in previous:verify(d,stem)
    if H.digest(src)!=H.B.SHA['train']:raise ValueError('wrong TRAIN corpus')
    configure(d,name);out=path(d,name)
    if name=='context-cv2':result=H.run(src,out,lambda p:None)
    elif name=='context-archive-v2':result=A.run(src,d)
    elif name=='terminal-source':result=D.prepare(src)[-1]
    elif name=='terminal-kernel':result=K.run(src,out)
    elif name=='terminal-shape':result=S.run(src,out)
    elif name=='terminal-reach':result=E.run(src,d)
    elif name=='nested-features':result=F.run(src,out,lambda p:None)
    elif name=='nested-tilt':result=N.run(src,out)
    if result['source_sha']!=source(STAGES[name]):raise ValueError('unexpected generator source')
    result['refit']=dict(adapter=source_name(),parents=previous.copy(),
        note='Local refit using new receipts; any historical input label is a citation, not artifact identity.')
    with out.open('x')as f:json.dump(result,f,indent=2,sort_keys=True)
    previous[name]=H.digest(out)
    tmp=d/'refit-receipts.pending'
    with tmp.open('x')as f:json.dump(previous,f,indent=2)
    tmp.replace(record)
    print(name,previous[name],result.get('totals',result.get('tested','ok')))
def source_name():return H.digest(Path(__file__))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--stage',choices=STAGES,required=True)
    p.add_argument('--directory',type=Path,required=True);a=p.parse_args()
    stage(a.directory,a.train,a.stage)
