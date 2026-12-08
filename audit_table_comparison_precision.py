"""Isolate cancellation in the learned comparison head at fixed hard addresses."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch

from audit_table_hard_binding import panels
from portable_optimizer import public_model
from train_table_comparison_factor import Compare


@torch.inference_mode()
def evaluate(model,data):
    wide=deepcopy(model).double()
    joint={}
    for name,panel in data:
        z32=[];z64=[];hits32=[];hits64=[];official=[];parity=[];roles=[];t32=t64=0.
        for r,c,x,q,y,p,ds in panel:
            _, role, op=model(r,c,x,q)
            at=torch.stack([w.argmax(1) for w in role],1)
            i=torch.arange(len(at))
            a,b=x[i,at[:,0],at[:,2]],x[i,at[:,1],at[:,2]]
            begin=perf_counter();s=model.readout(a,b,op);t32+=perf_counter()-begin
            begin=perf_counter();w=wide.readout(a.double(),b.double(),op.double());t64+=perf_counter()-begin
            z32.append(s.eq(0));z64.append(w.eq(0));hits32.append(s.gt(0).eq(y));hits64.append(w.gt(0).eq(y))
            roles.append(at.eq(p).all(1)&op.gt(0).eq(ds.bool()))
            exact=torch.where(op.gt(0),a>b,a<b)
            official.append(exact.eq(y));parity.append(w.gt(0).eq(exact))
        hit=lambda ar:torch.stack(ar).all(0)
        x,y=hit(hits32),hit(hits64)
        joint[name]=dict(n=len(x), fp32=int(x.sum()),fp64=int(y.sum()),
                         repairs=int((~x&y).sum()),regressions=int((x&~y).sum()),
                         offline_exact_on_predictions=int(hit(official).sum()),
                         fp64_parity_with_offline_on_all_four=int(hit(parity).sum()),
                         all_roles_and_directions=int(hit(roles).sum()),
                         model_error_with_all_roles_32=int((~x&hit(roles)).sum()),
                         model_error_with_all_roles_64=int((~y&hit(roles)).sum()),
                         zero_logits_f32=int(torch.stack(z32).sum()),zero_logits_f64=int(torch.stack(z64).sum()),
                         readout_wall_f32_s=t32,readout_wall_f64_s=t64)
    return joint


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights",nargs="+",type=Path)
    a=p.parse_args()
    torch.set_num_threads(1)
    data=list(panels())
    records={}
    for path in a.weights:
        state,cfg=public_model(path)
        model=Compare(cfg["arm"]).eval()
        model.load_state_dict(state)
        records[f'{cfg["seed"]}-{cfg["arm"]}']=evaluate(model,data)
    print(json.dumps(records,indent=2,allow_nan=False))
