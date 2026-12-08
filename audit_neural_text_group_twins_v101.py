"""V101: identical architecture and identical original query-switch examples."""
from argparse import ArgumentParser
from pathlib import Path
from audit_neural_text_digit_selection_v99 import run


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','comparator','proof','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture-sha',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--variant',choices=('v99','v100','v101'),required=True)
    p.add_argument('--arm',choices=('active','control'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);a=p.parse_args()
    if a.variant=='v101':
        from train_neural_text_group_twins_v101 import load_model,score_row
    elif a.variant=='v100':
        from train_neural_text_digit_attention_v100 import load_model,score_row
    else:
        from train_neural_text_digit_selection_v99 import load_model,score_row
    def guarded_load(path):
        model,cfg=load_model(path)
        if cfg['arm']!=a.arm:raise ValueError('wrong frozen arm')
        return model,cfg
    run(a,model_api=(guarded_load,score_row),min_rows=24)
