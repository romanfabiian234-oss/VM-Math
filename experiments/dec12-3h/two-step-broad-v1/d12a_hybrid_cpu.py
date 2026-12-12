"""Opt-in hybrid inference: a small explicit relational factor and a GRU.
The lexical groups are manually designed; coefficients use TRAIN only.
The learned model has no guarantee of correct language interpretation.
"""
import json,hashlib,argparse
from pathlib import Path
import numpy as np
import torch
import d12a_tiny_cpu as tiny
import d12a_broad_package as core
import d12a_projection_runtime as runtime
import d12a_role_geometry as role

def normalize(z):
    a=np.asarray(z,dtype=np.float64)
    return (a-a.mean(-1,keepdims=True))/np.maximum(1e-8,a.std(-1,keepdims=True))

class Hybrid:
    def __init__(self,models,role_archive,role_digest):
        if not models:raise ValueError('provide at least one neural model')
        self.models=models
        self.weights=[torch.tensor(x,dtype=torch.float64) for x in tiny.read(role_archive,role_digest)]
    @torch.inference_mode()
    def scores(self,view):
        reference=runtime.logits(self.models,view)
        features=role.predict(self.weights,view,'bound')
        for (atom,values,z),extra in zip(reference,features,strict=True):
            yield atom,values,normalize(z)+normalize(extra)[None,:]
    def predict(self,text,*,domain='integer',pooling='path',grouped_thousands=False):
        runtime._policy(domain,pooling)
        try:parsed=tiny.normalize(text,grouped_thousands=grouped_thousands)[1]
        except ValueError as e:return dict(status='abstain',reason=str(e))
        atom,ns,z=next(self.scores([parsed]))
        p,y=runtime.decode(ns,z,domain,pooling)
        return dict(status='research_candidate',slots=ns,implicit_atom=atom,plan=p,checked_integer_answer=y,domain=domain,pooling=pooling)

def benchmark(engine,path,*,legacy=False):
    buf=path.read_bytes()
    if hashlib.sha256(buf).hexdigest()!='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14':
        raise ValueError('test pin mismatch')
    lines=buf.splitlines();index=[];cases=[]
    for i,line in enumerate(lines):
        text=json.loads(line)['question']
        try:parsed=core.parse_extended(text) if legacy else tiny.normalize(text)[1]
        except ValueError:continue
        cases.append(parsed);index.append(i)
    outcomes={'signed':[],'support':[]}
    for b in range(0,len(cases),32):
        for h,ns,z in engine.scores(cases[b:b+32]):
            for key,domain,policy in [('signed','integer','path'),('support','nonnegative_final','function')]:
                outcomes[key].append([runtime.decode(ns,q,domain,policy)[1] for q in [*(z[i:i+1]for i in range(len(z))),z]])
    gold=[core.final(json.loads(lines[i])['answer']) for i in index]
    counts={k:[sum(y==values[j] for y,values in zip(gold,pred,strict=True)) for j in range(len(engine.models)+1)] for k,pred in outcomes.items()}
    return dict(total=len(lines),answered=len(index),legacy=legacy,correct=counts,
      note='Single model counts in supplied order followed by posterior ensemble. Support is a diagnostic nonnegative-final condition only. Legacy parsing exists solely to reproduce the original frozen cohort.')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',nargs=2,action='append',required=True,metavar=('ARCHIVE','SHA256'))
    parser.add_argument('--geometry',nargs=2,required=True,metavar=('VMG','SHA256'))
    parser.add_argument('--test',type=Path);parser.add_argument('--prompt')
    parser.add_argument('--legacy-benchmark',action='store_true')
    a=parser.parse_args()
    if (a.test is None)==(a.prompt is None):parser.error('choose --test OR --prompt')
    if a.prompt is not None and a.legacy_benchmark:parser.error('legacy parsing is for pinned benchmarks only')
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    models=[core.Virtual.from_archive(Path(f).read_bytes(),d) for f,d in a.model]
    with Path(a.geometry[0]).open('rb') as f:payload=f.read(14000)
    scorer=Hybrid(models,payload,a.geometry[1])
    result=scorer.predict(a.prompt) if a.prompt is not None else benchmark(scorer,a.test,legacy=a.legacy_benchmark)
    print(json.dumps(result,sort_keys=True))
