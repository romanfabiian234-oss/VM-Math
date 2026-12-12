"""Held exact signed class, macro confidence and fixed gates after logit commit."""
from pathlib import Path
import argparse,time,json,math
from hashlib import sha256
import d12xar_instruction_forecast as H
from d12xar_instruction_model import D,np
def rational(p):
    i,j,k,u,v=p
    if (u,v)in ((3,2),(3,5),(2,3)):
        return ('product_ratio',{(3,2):j,(3,5):i,(2,3):k}[u,v])
    return D.C.algebra(p)
def rational_groups():
    groups={}
    for p in D.C.P:
        a=D.C.algebra(p);r=rational(p)
        assert groups.setdefault(a,r)==r
    assert len(groups)==80 and len(set(groups.values()))==68
    return np.asarray([list(groups.values()).index(r)for r in groups.values()])
def truth():
    catalog={}
    for p in D.C.P:catalog.setdefault(D.C.algebra(p),len(catalog))
    result={}
    texts=H.texts()
    for k,(rows,cross)in H.panels().items():
        correct=np.array([j for j,g in rows.items()for p in g for a in D.layout(cross)])
        known=np.array([catalog[D.C.algebra(D.parse(s))]for s in texts[k]])
        assert np.array_equal(correct,known)
        result[k]=correct
    return result
def stats(z,y,r):
    assert z.shape==(len(y),80) and np.isfinite(z).all()
    w=1./np.bincount(y,minlength=80)[y]/len(set(y.tolist()))
    assert np.isclose(w.sum(),1.)
    top=z.argmax(1);hit=top==y;rp=r[top]==r[y]
    x=z.astype(np.float64)
    x-=x.max(1,keepdims=True)
    lp=x-np.log(np.exp(x).sum(1,keepdims=True))
    p=np.exp(lp);brier=((p-np.eye(80)[y])**2).sum(1)
    return dict(exact=float(w@hit),nll=-float(w@lp[np.arange(len(y)),y]),brier=float(w@brier),
      rational=float(w@rp),rational_only=int((rp&~hit).sum()),hard=int(hit.sum()),n=len(y),
      whole=sum(int(hit[y==g].all())for g in set(y.tolist())),classes=len(set(y.tolist())),
      ties=int(((x==0).sum(1)>1).sum()))
def gates(scores):
    a={k:v['held_cross']['exact']for k,v in scores.items()};b={k:v['train_cross']['exact']for k,v in scores.items()}
    u=a['mnar_group'];v=b['mnar_group']
    null=max(1/18,a['mnar_shuffle'],a['mnar_mask'],a['mnar_bag'])
    slack=dict(absolute=u-.75,point=u-a['mnar_point']-.05,
      null=u-null-.10,clean=u-a['clean']+.10,train=v-b['mnar_point']+.02)
    # Exact macro values are integer multiples of 1/(18*16*2) or
    # 1/(62*16*12). Tolerance solely for summation roundoff at equality.
    return dict(slack=slack,passed=min(slack.values())>=-1e-12,
       mechanism=u-a['mnar_blind']>=.03-1e-12,objective=u-a['mnar_ce']>=.03-1e-12)
def run(out):
    t=time.time();base=out.parent/'d12xar-instruction-forecast.json'
    manifest=json.loads(base.read_bytes())
    assert manifest['source_sha']==D.sha(H.__file__)and manifest['model']==D.sha(H.M.__file__)
    fit=out.parent/'d12xar-instruction-fit.json'
    assert D.sha(fit)==manifest['fit']
    z={}
    for item in manifest['records']:
        seed,a=item['seed'],item['arm']
        f=base.with_suffix(f'.{seed}.{a}.private.npz')
        assert D.sha(f)==item['archive']
        with np.load(f,allow_pickle=False)as data:
            z[seed,a]={k:data[k]for k in data.files}
        assert {k:sha256(v.tobytes()).hexdigest()for k,v in z[seed,a].items()}==item['panels']
    assert len(z)==36
    assert manifest['text']=={k:D.digest(v)for k,v in H.texts().items()}
    r=rational_groups();y=truth()
    result=[]
    for seed in D.SEEDS:
        scores={a:{k:stats(z[seed,a][k],v,r)for k,v in y.items()}for a in D.ARMS}
        result.append(dict(seed=seed,scores=scores,gate=gates(scores),
         equal_clean={k:bool(np.array_equal(z[seed,'clean'][k],z[seed,'full_group'][k]))for k in y}))
    fit_records=json.loads(fit.read_bytes())['records']
    return dict(route='instruction-score-locked',start=t,end=time.time(),source_sha=D.sha(__file__),
      forecast_sha=D.sha(base),protocol=D.sha('d12xar_instruction_protocol.md'),records=result,
      fit_seconds=sum(a['fit']for a in fit_records),forward_seconds=sum(a['forecast_seconds']for a in manifest['records']),
      parser={k:len(v)for k,v in y.items()},raw_input_only=True,arithmetic_score='signed partial function; not deployment or natural language',
      passed=all(v['gate']['passed']for v in result))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads');args=p.parse_args()
    r=run(args.out)
    with args.out.open('x')as f:json.dump(r,f,indent=1,sort_keys=True)

