"""Attribution only: provide externally known depth two, but no operands or operators."""
from argparse import ArgumentParser
from pathlib import Path

from audit_asdiv_dag_transfer_v93 import run


def as_known(two_static_logits):
    """Use exactly the already available prefix; replace the STOP head only."""
    z={k:v[:,:2] for k,v in two_static_logits.items()}
    stop=z['stop_logits'].clone()
    stop[:,0,0]=0;stop[:,0,1]=-1
    stop[:,1,0]=-1;stop[:,1,1]=0
    z['stop_logits']=stop
    z['runtime_steps']=2
    return z


def score_at_two(variant):
    if variant=='v79':
        from neural_grounded_dag_v79 import collate,choose
    else:
        from neural_dag_joint_pointers_v90 import collate,choose
    def evaluate(model,row):
        x=collate([row['prompt']]); n=int(x['num_mask'].sum())
        return choose(as_known(model(**x,dynamic=False)),n)
    return evaluate

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--variant',choices=('v79','v90','v92'),required=True)
    p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);a=p.parse_args()
    run(a,score_override=score_at_two(a.variant),outcome_note='Diagnostic receives known depth=2 from ASDiv scope. Neither operand, operation nor answer is supplied; not autonomous evaluation.')
