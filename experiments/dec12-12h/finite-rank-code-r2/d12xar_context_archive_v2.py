"""Read-only replay: exact state provenance and paired failure taxonomy."""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from functools import lru_cache
import argparse,json
import d12xar_context_cv2 as H
J=H.J;B=H.B;Q=H.R.D.C.Q;np=H.np;torch=H.torch
@lru_cache(None)
def orbit(p):
    slots=sorted(p[:3])
    return Q.orbit(tuple(slots.index(i)for i in p[:3])+tuple(p[3:]))
def category(p,q):
    if B.ext.key(p)==B.ext.key(q):return 'exact'
    if sorted(p[:3])!=sorted(q[:3]):return 'support'
    if B.ext.rational_key(p)==B.ext.rational_key(q):return 'exact_domain'
    if orbit(p)==orbit(q):return 'roles'
    return 'composition'
def run(src,folder):
    J.setup();specs=J.source(src);name='d12xar-context-cv2'
    p=folder/(name+'.json');d=json.loads(p.read_bytes())
    assert H.digest(Path(H.__file__))==d['source_sha']
    for m in (J,J.D,H.R,H.R.D,H.R.D.C,Q,H.R.D.E,H.B,H.U,H.W,H.C,H.P):
        assert H.digest(Path(m.__file__))==d['source_hashes'][m.__name__]
    pin=d['artifacts'];tested=Counter();tax=defaultdict(Counter);compare=defaultdict(Counter)
    def load(tag):
        path=folder/(tag+'.private.npz')
        assert H.digest(path)==pin[tag]['file']
        with np.load(path,allow_pickle=False)as saved:arrays=dict(saved)
        assert B.fingerprint(H.data_hash(arrays))==pin[tag]['tensor_hash']
        tested['files']+=1;tested['arrays']+=len(arrays)
        return arrays
    for k in range(3):
        train,rows,aux,first,X,test=J.split(specs,k)
        packed=J.data(rows,first,X);assert d['folds'][k]['vocab']==B.fingerprint(packed['v'])
        prefix=name+f'-f{k}'
        dec=load(prefix+'-decisions');load(prefix+'-base')
        texts=[r[0]for r in test]
        for arm in J.ARMS:
            raw=[]
            for seed in J.SEEDS:
                tag=prefix+f'-{arm}-{seed}'
                state=load(tag)
                model=J.init(packed)
                model.load_state_dict({u:torch.from_numpy(v)for u,v in state.items()},strict=True)
                pred=J.predict(model.eval(),packed['v'],arm,texts)
                assert sha256(b''.join(z.tobytes()for z in pred)).hexdigest()==pin[tag]['fixture']
                raw.append(pred);tested['exact_fixture']+=1;tested['exact_rows']+=len(test)
            direct=[]
            for row,z in zip(test,zip(*raw)):
                q,v=J.U.decode(row[2],np.mean(z,axis=0)[None,:])
                direct.append([int(B.ext.key(q)==B.ext.key(row[1])),int(v==row[3]),-1,*q])
            assert sum(r[0]for r in direct)==d['folds'][k][arm+'_standalone']['exact']
            dec[arm+'_direct']=np.asarray([direct])
        for arm,arr in dec.items():
            for i,(_,p,x,y,_)in enumerate(test):
                q=tuple(map(int,arr[-1,i,3:]));cat=category(p,q)
                assert (cat=='exact')==bool(arr[-1,i,0])
                tax[arm][cat]+=1
                tax[arm]['same_orbit']+=orbit(q)==orbit(p)
                tax[arm]['accidental']+=int(cat!='exact'and arr[-1,i,1]==1)
                ref=dec['base'][-1,i];g=tuple(map(int,ref[3:]))
                compare[arm]['wins']+=int(arr[-1,i,0]>ref[0])
                compare[arm]['losses']+=int(arr[-1,i,0]<ref[0])
                compare[arm]['different_functions']+=B.ext.key(q)!=B.ext.key(g)
                compare[arm]['wins_composition']+=int(cat=='exact'and category(p,g)=='composition')
                compare[arm]['lost_composition']+=int(cat=='composition'and ref[0]==1)
    assert tested['exact_fixture']==36 and tested['files']==42
    return dict(route='frozen_context_reader_replay',source_sha=H.digest(Path(__file__)),run_sha=H.digest(folder/(name+'.json')),
        tested=tested,taxonomy=dict(tax),paired_vs_base=dict(compare),
        limits='No refit. Exact replay for all 36 reader models and checksums for 3 old chart and 3 decision archives. Exposed TRAIN only. Error priority support then rational agreement/domain then role permutation then changed exact-function orbit. Direct rows use each reader alone; other arms are original fixed fusions. No new predictions used for model selection.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--train',type=Path);p.add_argument('--out',type=Path)
    a=p.parse_args();data=run(a.train,a.out.parent)
    with a.out.open('x')as f:json.dump(data,f,indent=2,sort_keys=True)
