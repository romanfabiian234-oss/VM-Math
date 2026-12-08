"""Measure whether the learned lexical adapter actually changes frozen pointer decisions."""
from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_lexical_calibrated_goal_v62 import NEW_SEAL
from audit_final_action_clause_v58 import PANEL_SHA
from experiment_queue import atomic


def run(a):
    import torch
    from train_neural_lexical_calibrated_goal_v62 import load_model
    from neural_lexical_calibrated_goal_v62 import collate
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    c,w=process_time(),perf_counter()
    model,cfg=load_model(a.weights)
    if cfg['arm']!=a.arm or cfg['seed']!=a.seed:raise ValueError("unexpected frozen lexical model")
    metric=defaultdict(Counter); maxima=defaultdict(float)
    with torch.inference_mode():
        for name,fixture,expect in (('trap_panel',a.trap,NEW_SEAL),('direct_panel',a.direct,PANEL_SHA)):
            b=fixture.read_bytes()
            if sha256(b).hexdigest()!=expect:raise ValueError("wrong frozen diagnostic input")
            rows=json.loads(b)['items']
            for row in rows:
                x,_=collate([dict(prompt=row['prompt'],prefix_value=row['prefix_value'])],arm="full")
                rec={}
                h1=model.overlap_projection.register_forward_hook(lambda _m,_a,z:rec.update(proj=z))
                h2=model.overlap_gate.register_forward_hook(lambda _m,_a,z:rec.update(gate=z))
                try:y=model(**x)
                finally:h1.remove();h2.remove()
                m=x['num_mask'][0]
                if tuple(rec)!=('proj','gate'):raise ValueError("bad lexical gate invocation")
                residual=(rec['proj'].tanh()*rec['gate'].sigmoid()).mean(-1)[0]
                h=model.overlap_projection.register_forward_hook(lambda _m,_a,z:torch.zeros_like(z))
                try:z=model(**x)
                finally:h.remove()
                emitted=y['pointer_logits'][0,m]-z['pointer_logits'][0,m]
                if not torch.allclose(emitted,residual[m],rtol=1e-4,atol=2e-6):
                    raise ValueError("ablation changed unrelated pointer path")
                safe=y['pointer_logits'][0,m];disabled=z['pointer_logits'][0,m]
                t=row['final_number_index'];before=int(safe.argmax());after=int(disabled.argmax())
                values=dict(rows=1,ptr_with=before==t,ptr_without=after==t,switched=before!=after,
                     operator_switched=int(y['operation_logits'].argmax())!=int(z['operation_logits'].argmax()),
                     any_residual=bool((emitted.abs()>1e-8).any()),
                     any_lexical_feature=bool(x['lexical_overlap'].abs().sum()>0),
                     signed_residual_range_sum=float((emitted.max()-emitted.min()).item()),
                     abs_residual_max_sum=float(emitted.abs().max().item()),
                     naked_pointer_margin_sum=float((disabled.topk(2).values[0]-disabled.topk(2).values[1]).item()))
                grouping=[name]
                if name=='trap_panel':grouping.append(name+(':artifact_trap' if row['lexical_trap'] else ':clean'))
                for g in grouping:
                    metric[g].update(values)
                    maxima[g]=max(maxima[g],float(emitted.abs().max().item()))
    if a.out.exists():raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    atomic(a.out,dict(results=metric,max_abs_observed_residual=maxima,
       weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w,
       scope="matched frozen logits with and without the learned lexical residual only; not deployment or tuning"))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ('weights','trap','direct','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--arm',choices=('active','detached'),required=True)
    p.add_argument('--seed',type=int,choices=(37,83),required=True);p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args())
