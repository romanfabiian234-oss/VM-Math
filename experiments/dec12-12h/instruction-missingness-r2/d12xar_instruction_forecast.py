"""Lock all 36 x 2,688 text-only forecasts before scoring. No ranking or calibration here."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
import d12xar_instruction_model as M
from d12xar_instruction_model import D,torch,np
def panels():
    tr,held=D.split()
    return {'held_cross':(held,True),'held_same':(held,False),'train_cross':(tr,True)}
def texts():
    return {k:[D.sentence(p,a)for g in rows.values()for p in g for a in D.layout(cross)] for k,(rows,cross)in panels().items()}
def run(out,t):
    st=time.time();M.setup(t)
    fit=out.parent/'d12xar-instruction-fit.json';data=json.loads(fit.read_bytes())
    assert data['source_sha']==D.sha('d12xar_instruction_fit.py')
    assert D.sha(M.__file__)==data['model']and len(data['records'])==36
    assert data['threads']==t and data['data']==M.DATA
    ss=texts();ts={k:M.tokenize(v)for k,v in ss.items()}
    fixtures={s:M.tokenize(M.pin(out.parent,s)['texts'][0])for s in D.SEEDS}
    records=[]
    for a in data['records']:
        seed,arm=a['seed'],a['arm']
        state=fit.with_suffix(f'.{seed}.{arm}.private.npz')
        net=M.restore(state,a['archive'])
        assert M.net_digest(net)==a['state']
        check=M.forecast(net,fixtures[seed],arm)
        assert sha256(check.tobytes()).hexdigest()==a['fixture']
        start=time.perf_counter()
        pred={k:M.forecast(net,x,arm)for k,x in ts.items()}
        elapsed=time.perf_counter()-start
        assert all(np.isfinite(x).all()and x.shape==(len(ss[k]),80)for k,x in pred.items())
        file=out.with_suffix(f'.{seed}.{arm}.private.npz')
        with file.open('xb')as f:np.savez(f,**pred)
        with np.load(file,allow_pickle=False)as z:
            assert all(np.array_equal(z[k],x)for k,x in pred.items())
        records.append(dict(seed=seed,arm=arm,archive=D.sha(file),state=a['state'],
            forecast_seconds=elapsed,panels={k:sha256(v.tobytes()).hexdigest()for k,v in pred.items()}))
    return dict(route='instruction-forecast-lock',source_sha=D.sha(__file__),fit=D.sha(fit),
         text={k:D.digest(v)for k,v in ss.items()},model=D.sha(M.__file__),start=st,stop=time.time(),
         records=records)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);args=p.parse_args()
    r=run(args.out,args.threads)
    with args.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)

