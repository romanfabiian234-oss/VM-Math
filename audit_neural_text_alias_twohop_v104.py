"""Test a generic second lexical edge against a rotated evidence control."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import torch
from audit_neural_text_digit_selection_v99 import run
from audit_neural_text_alias_bridges_v103 import check as base_check
from neural_text_alias_twohop_v104 import collate


def check(rows):
    base=base_check(rows);pairs=defaultdict(list)
    for r in rows:
        if r.get('pair_id') is not None:pairs[r['pair_id']].append(r)
    seen=defaultdict(int)
    for u,v in pairs.values():
        if u.get('pair_family')!='definition_swap':continue
        depth=u.get('bridge_depth','not_reported')
        f=collate([u['prompt'],v['prompt']],arm='active')['twohop_features']
        seen[f'definition_swap_depth_{depth}']+=1
        seen[f'definition_swap_depth_{depth}_changed_new_features']+=int(not torch.equal(f[0],f[1]))
    return dict(base,twohop=dict(seen))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','comparator','proof','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture-sha',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--variant',choices=('v103','v104'),required=True);p.add_argument('--arm',choices=('active','control'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);a=p.parse_args()
    if a.variant=='v104':
        from train_neural_text_alias_twohop_v104 import load_model,score_row
    else:
        from train_neural_text_alias_bridges_v103 import load_model,score_row
    def guarded(path):
        model,cfg=load_model(path)
        if cfg['arm']!=a.arm:raise ValueError('wrong model arm')
        return model,cfg
    run(a,model_api=(guarded,score_row),min_rows=24,preflight=check)
