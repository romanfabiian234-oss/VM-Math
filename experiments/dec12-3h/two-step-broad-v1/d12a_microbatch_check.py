"""Reproduce CPU microbatch results directly from original training archives."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import numpy as np
import torch
from d12a_microbatch import Service
from d12a_plain_integer import normalize
import d12a_projection_runtime as runtime
import d12a_broad_package as core

def metrics(samples):
    m=np.asarray(samples)*1e-6
    return dict(calls=len(samples),sum_ms=float(m.sum()),median=float(np.median(m)),
      p95=float(np.quantile(m,.95)),p99=float(np.quantile(m,.99)),maximum=float(m.max()))

def test(models,test,*,full=False):
    buf=test.read_bytes()
    if hashlib.sha256(buf).hexdigest()!='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14':
        raise ValueError('test pin mismatch')
    texts=[json.loads(x)['question'] for x in buf.splitlines()];eligible=[];prepared=[]
    for text in texts:
        try:parsed=normalize(text)[1]
        except ValueError:continue
        eligible.append(text);prepared.append(parsed)
    if len(eligible)!=719:raise ValueError('strict profile changed')
    service=Service(models);out={}
    methods=('packed','single','auto')
    for size in (2,4,8):
        for method in methods:
            for _ in range(3):service._call(eligible[:size],'integer','path',False,method)
        cpu={name:[] for name in methods};wall={name:[] for name in methods}
        mismatch={name:0 for name in methods}
        n=0
        for j in range(len(eligible)//size):
            batch=eligible[j*size:(j+1)*size]
            results={}
            for ix in range(3):
                method=methods[(ix+j)%3]
                w=time.perf_counter_ns();c=time.process_time_ns()
                replies=service._call(batch,'integer','path',False,method)
                elapsed=time.process_time_ns()-c;ew=time.perf_counter_ns()-w
                cpu[method].append(elapsed);wall[method].append(ew);results[method]=replies
            for method in methods:
                mismatch[method]+=sum(a!=b for a,b in zip(results['packed'],results[method],strict=True))
            n+=size
        out[str(size)]=dict(eligible=n,disagreements=mismatch,wall_ms={k:metrics(v)for k,v in wall.items()},
           cpu_ms={k:metrics(v)for k,v in cpu.items()},cpu_vs_better=min(sum(cpu[k]) for k in ('packed','single'))/sum(cpu['auto']),
           wall_vs_better=min(sum(wall[k]) for k in ('packed','single'))/sum(wall['auto']))
    extra={}
    if full:
        # Separate untimed metric: mixed refusals, reorder, arbitrary lengths and
        # boundary sizes including large batches with transparent fallback.
        n=0;diff=0
        for size in (1,2,4,8,9,16,128):
            for domain,pool in (('integer','path'),('nonnegative_final','function')):
                for i in range(0,len(texts),size):
                    batch=texts[i:i+size]
                    base=service._call(batch,domain,pool,False,'packed')
                    mixed=service.predict(batch,domain=domain,pooling=pool)
                    diff+=sum(x!=y for x,y in zip(base,mixed,strict=True));n+=len(batch)
        extra.update(raw_views=n,raw_payload_changes=diff)
        ndec=0;diff=0;peak=0.
        for size in (2,4,8):
            for i in range(0,len(prepared),size):
                batch=prepared[i:i+size]
                x=runtime.logits(models,batch);y=service.engine.scores(batch)
                for a,b in zip(x,y,strict=True):
                    if a[:2]!=b[:2]:raise ArithmeticError('slot alignment')
                    peak=max(peak,float(abs(a[2]-b[2]).max()))
                    for domain in runtime.DOMAINS:
                        for pooling in runtime.POOLING:
                            left=runtime.decode(a[1],a[2],domain,pooling)
                            right=runtime.decode(b[1],b[2],domain,pooling)
                            ndec+=1;diff+=int(left!=right)
        extra.update(decision_views=ndec,decision_changes=diff,max_logit_error=peak)
    return dict(route='warm_cpu_microbatch',records=out,stress=extra,
        note='Signed path, one CPU thread, five models. Three-way rotating order. Each size uses maximum complete groups among 719 strict eligible inputs, no artificial padding to fill the final call. Times include raw guard, model and arithmetic decoding. Stress includes all raw records including rejected prompts, not part of timing.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'),required=True)
    p.add_argument('--test',type=Path,required=True);p.add_argument('--full',action='store_true')
    a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    if len(a.model)!=5:raise ValueError('this study uses five archives')
    ms=[core.Virtual.from_archive(Path(f).read_bytes(),s) for f,s in a.model]
    print(json.dumps(test(ms,a.test,full=a.full),sort_keys=True))
