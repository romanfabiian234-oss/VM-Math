"""Reuse frozen V90 step metrics for a changed-value/digit-masked matched cohort."""
from argparse import ArgumentParser
from pathlib import Path

from audit_dag_joint_pointers_v90 import run

if __name__=='__main__':
    from train_neural_dag_numeric_features_v96 import load_model,score_row
    p=ArgumentParser(description=__doc__)
    for k in ('weights','out','fixture'):p.add_argument('--'+k,type=Path,required=k!='fixture')
    p.add_argument('--fixture-sha');p.add_argument('--cohort',choices=('fresh','official'),required=True)
    p.add_argument('--arm',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    run(p.parse_args(),model_api=(load_model,score_row),shared_numeral_multiset=True)
