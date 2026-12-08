"""Offline paired grounding assurance using the frozen V86 metric definitions."""
from argparse import ArgumentParser
from pathlib import Path
from audit_dag_local_pointer_v86 import run

if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):
        p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha')
    p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--arm',choices=('active','control'),required=True)
    p.add_argument('--variant',choices=('v86','v87'),default='v87')
    p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    if a.variant=='v86':
        from train_neural_dag_local_pointer_v86 import load_model,score_row
    else:
        from train_neural_dag_counterfactual_v87 import load_model,score_row
    run(a,(load_model,score_row))
