"""Read-only official TEST exact-trace robustness, no test training or raw export."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

from audit_gsm8k_two_step_planner import structural,replay
from experiment_queue import atomic
from vm_gsm8k_two_step_plan_data import SOURCE_SHA256,SOURCE_COMMIT,_screen


TEST_SHA256='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'


def normal(s):
    return ' '.join(s.casefold().split())


def cohort(train,test):
    btrain,btest=train.read_bytes(),test.read_bytes()
    if sha256(btrain).hexdigest()!=SOURCE_SHA256 or sha256(btest).hexdigest()!=TEST_SHA256:
        raise ValueError('expected pinned distinct source partitions')
    trainrows=[json.loads(row) for row in btrain.splitlines()]
    testrows=[json.loads(row) for row in btest.splitlines()]
    if len(trainrows)!=7473 or len(testrows)!=1319:raise ValueError('unexpected source partition sizes')
    known={normal(r['question']) for r in trainrows}; seen=set()
    accept=[];counts=Counter()
    for j,r in enumerate(testrows):
        key=normal(r['question'])
        if key in known:counts['exact_normalized_train_overlap']+=1;continue
        if key in seen:counts['duplicate_test_text']+=1;continue
        seen.add(key)
        why,row=_screen(r,j)
        if why is not None:counts[why]+=1;continue
        if row['provenance']['max_trace_value']>127:
            counts['above_bound127']+=1;continue
        accept.append(row)
    if len(accept)<12 or len(accept)+sum(counts.values())!=1319:
        raise ValueError('unexpected test coverage; no model evaluated')
    descriptor=dict(source_commit=SOURCE_COMMIT,source_sha256=TEST_SHA256,source_rows=len(testrows),
        screening_counts=dict(counts),eligible=len(accept),
        fingerprint=sha256(json.dumps([sha256(normal(r['text']).encode()).hexdigest() for r in accept]).encode()).hexdigest(),
        op_pairs=dict(Counter(''.join(r['plan'][1::2]) for r in accept)),
        within31=sum(r['provenance']['max_trace_value']<=31 for r in accept))
    return accept,descriptor


def run(a):
    c,w=process_time(),perf_counter()
    rows,descriptor=cohort(a.train,a.test)
    result={}
    if not a.screen_only:
        import torch
        from neural_gsm8k_two_step_planner import collate,choose
        from train_neural_gsm8k_two_step_v19 import load_model as v19
        from train_neural_gsm8k_operand_v21 import load_model as v21
        from train_neural_gsm8k_balanced_v23 import load_model as v23
        loaders={19:v19,21:v21,23:v23}
        if any(int(item[0])==24 for item in a.model):
            from train_neural_gsm8k_aux_v24 import load_model as v24
            loaders[24]=v24
        torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
        for version,arm,seed,path in a.model:
            path=Path(path);key=f'v{version}-{arm}-{seed}'
            if key in result:raise ValueError('duplicate predeclared model')
            model,cfg=loaders[int(version)](path)
            if cfg['seed']!=int(seed) or cfg['arm']!=arm:raise ValueError('model is not the predeclared match')
            totals=Counter();small=Counter()
            with torch.inference_mode():
                for r in rows:
                    text=r['text'];nums=list(map(int,re.findall(r'[0-9]+',text)))
                    batch=collate([text],arm=cfg['model_arm'])
                    if int(batch['num_mask'].sum())!=len(nums):raise ValueError('physical inventory differs')
                    pred=choose(model(**batch),num_count=len(nums))['plan']
                    gold=r['plan'];_,y=replay(gold,nums)
                    if y!=r['answer']:raise ValueError('annotation replay changed')
                    n=bool(pred and replay(pred,nums)[1]==y)
                    e=bool(pred and structural(pred)==structural(gold))
                    if e and not n:raise ValueError('equivalence replay changed')
                    v=dict(rows=1,exact_plan=pred==gold,equivalent_plan=e,offline_numeric=n,answer_only=n and not e,
                           exact_first=bool(pred and pred[1]==gold[1]),
                           exact_second=bool(pred and pred[3]==gold[3]),
                           both_operators=bool(pred and pred[1::2]==gold[1::2]))
                    totals.update(v)
                    if r['provenance']['max_trace_value']<=31:small.update(v)
            result[key]=dict(total=totals,within31=small,weights_sha256=sha256(path.read_bytes()).hexdigest())
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=result,benchmark=descriptor,mode='screen_only' if a.screen_only else 'evaluate',
           cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
           methodology='entire strict executable subset from pinned official TEST; no raw publication, no training, arithmetic verification after committing a learned plan'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--test',type=Path,required=True)
    p.add_argument('--model',action='append',nargs=4,default=[],metavar=('VERSION','ARM','SEED','WEIGHTS'))
    p.add_argument('--screen-only',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.screen_only==bool(a.model):p.error('choose screening or explicit frozen models')
    run(a)
