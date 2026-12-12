"""Repeat the single-prompt runtime comparison using only the public Python files."""
from pathlib import Path
import argparse,hashlib,json,time
import numpy as np
import torch
from d12a_fused_cpu import Fused,core,runtime

def run(models,test):
    buf=test.read_bytes()
    if hashlib.sha256(buf).hexdigest()!='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14':
        raise ValueError('incorrect GSM8K test content')
    texts=[json.loads(s)['question'] for s in buf.splitlines()]
    engine=Fused(models)
    order=np.random.default_rng(7351).permutation(len(texts)).tolist()
    compare=(lambda text,**kw:runtime.predict(models,text,**kw),engine.predict)
    for n in range(3,7):runtime._index(n)
    for n in range(8):
        for f in compare:f('There are 3 groups of 5 cards and 7 loose cards. What is the total?')
    result=[];stored=[]
    for k,(domain,pooling) in enumerate((('integer','path'),('nonnegative_final','function'))):
        counts=0;errors=0;answers=[]
        elapsed=np.zeros((2,len(texts),2),dtype=np.int64)
        for ix,j in enumerate(order):
            data=[None,None]
            for arm in ((ix+k)%2,1-(ix+k)%2):
                start=time.perf_counter_ns();cpu=time.process_time_ns()
                data[arm]=compare[arm](texts[j],domain=domain,pooling=pooling)
                elapsed[arm,ix]=time.perf_counter_ns()-start,time.process_time_ns()-cpu
            errors+=int(data[0]!=data[1])
            if data[0]['status']=='research_candidate':
                counts+=1;answers.append((j,[q['checked_integer_answer'] for q in data]))
            else:elapsed[:,ix]=0
        total=elapsed.sum(axis=1)
        result.append(dict(domain=domain,pooling=pooling,eligible=counts,all_response_disagreements=errors,
            reference_total_ms=(total[0]*1e-6).tolist(),fused_total_ms=(total[1]*1e-6).tolist(),
            reference_over_fused=(total[0]/total[1]).tolist()))
        stored.append(answers)
    ys=[core.final(json.loads(s)['answer']) for s in buf.splitlines()]
    for info,answers in zip(result,stored):
        info['numeric_correct']=[sum(y[k]==ys[j] for j,y in answers) for k in range(2)]
    return dict(raw=len(texts),models=len(models),profiles=result,
         note='Timing vectors [wall, CPU], warm single-prompt parse + forward + posterior and arithmetic. Only eligible prompts timed. Explicit assumption on the second profile, not universal. No bitwise parity or extrapolation guaranteed.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',nargs=2,action='append',metavar=('ARCHIVE','SHA256'),required=True)
    p.add_argument('--test',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    ms=[core.Virtual.from_archive(Path(x).read_bytes(),h) for x,h in a.model]
    print(json.dumps(run(ms,a.test),indent=2))
