"""Experimental guard for impossible distinct-number depths, never enabled by default."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from time import process_time,perf_counter

from audit_gsm8k_official_test_planners import cohort
from audit_mixed_depth_v30 import semantically_equal
from experiment_queue import atomic


def legal_cap(logits,num_count):
    import torch
    # This research head has 2 and 3 operations, requiring 3/4 distinct
    # positions. Limit only impossible classes; no arithmetic or truth label.
    if num_count>=4:return logits
    if num_count!=3:raise ValueError('outside experimental distinct operand domain')
    x=logits.clone()
    x[...,1]=torch.finfo(logits.dtype).min
    return x


def run(a):
    import torch
    from neural_mixed_depth_story_v30 import collate,choose_dynamic
    from train_neural_temporal_event_op_v37 import load_model
    from vm_neural_grounded_pipeline import load_executor,execute_learned
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    cpu,w=process_time(),perf_counter()
    external,scope=([],{'type':'independent_ordinary_only'}) if a.original_only else cohort(a.train_source,a.test_source)
    red=a.original.read_bytes()
    if sha256(red).hexdigest()!=a.original_sha:raise ValueError('original fixture changed')
    orig=json.loads(red)['rows']
    if (a.original_only and len(orig)!=36) or (not a.original_only and (len(external)!=26 or len(orig)!=40)):
        raise ValueError('unexpected scope')
    net,cfg=load_model(a.weights); math=load_executor(a.executor,expected_sha256=a.executor_sha)
    if cfg['seed']!=a.seed:raise ValueError('unexpected weight seed')
    counts=defaultdict(Counter);clock=Counter()
    for panel,rows in [('official_strict_TEST',external),('ordinary_contrasts',orig)]:
        for row in rows:
            text=row['text'];digits=list(map(int,re.findall(r'[0-9]+',text))); n=len(digits)
            b=collate([text])
            if n!=int(b['num_mask'].sum()) or ((panel=='official_strict_TEST' or a.original_only) and n!=3):
                raise ValueError('not the bounded distinct operand scope')
            def mask(_,args,returned):
                return legal_cap(returned,n)
            hcount=[0]
            def step(*_):hcount[0]+=1
            with torch.inference_mode():
                receipt={}
                measured=net.cell.register_forward_hook(step)
                try:
                    for guard in [False,True]:
                        hcount[0]=0
                        h=net.depth.register_forward_hook(mask) if guard else None
                        t=perf_counter()
                        try:o=net(**b,dynamic=True)
                        finally:
                            if h is not None:h.remove()
                        p=choose_dynamic(o,num_count=n); plan=p['plan']
                        answer=execute_learned(math,digits,plan)
                        clock[f'{panel}:{guard}']+=perf_counter()-t
                        if hcount[0]!=p['actual_steps']:raise ValueError('actual recurrent steps differ')
                        receipt[guard]=(o,p,answer,hcount[0])
                finally:measured.remove()
            original,guarded=receipt[False],receipt[True]
            if n>=4:
                if (original[1:]!=guarded[1:] or any(not torch.equal(v,guarded[0][k]) for k,v in original[0].items() if torch.is_tensor(v))):
                    raise ValueError('guard altered a legal wide story')
            elif (guarded[3]!=2 or any(not torch.equal(v,original[0][k]) for k,v in guarded[0].items()
                   if torch.is_tensor(v) and k!='depth_logits')):
                raise ValueError('bad legal trace or changed unmasked prefix')
            gold=row['plan']
            for guard,(_,p,d,steps) in receipt.items():
                counts[f'{panel}:{guard}'].update(dict(rows=1,forward_steps=steps,
                      depth_correct=p['predicted_depth']==(len(gold)-1)//2,has_plan=p['plan'] is not None,
                      equivalent_plan=semantically_equal(p['plan'],gold),
                      learned_correct=d['status']=='ok' and d['answer']==row['answer']))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=counts,scope=scope,original_sha256=a.original_sha,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
       timing_seconds=clock,cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-w,
       methodology='raw text only, a hook removes impossible depth for 3 distinct visible numbers; no gold or exact fallback until scoring. Not deployed. Fixed unmasked prefix verified bitwise.'))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for key in ('train-source','test-source','weights','executor','original','out'):p.add_argument('--'+key,type=Path,required=True)
    for key in ('executor-sha','original-sha'):p.add_argument('--'+key,required=True)
    p.add_argument('--original-only',action='store_true')
    p.add_argument('--version',type=int,choices=(37,),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
