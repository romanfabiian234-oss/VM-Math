"""Prior-only cross-source operator-pair check; ASDiv never used for fitting or tuning."""
import argparse, collections

from research_gsm_role_margin_v416 import atomic_json,panels,TOKEN,OPS
from research_gsm_operator_retrieval_v423 import measure,pair,preds
from vm_asdiv_strict_two_step_evaluation import feasibility

def main():
    p=argparse.ArgumentParser()
    for k in ('asdiv','train','test','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    source,rows=feasibility(a.asdiv,a.train,a.test)
    T,_,_=panels(a.train,a.test,read_held=False)[0]
    cohort=[]
    for r in rows:
        tokens=tuple('<n>' if t.isascii() and t.isdigit() else t
                     for t in TOKEN.findall(r['text'].lower().replace('’',"'")))
        i,op,j,op2,k=r['plan']
        cohort.append((tokens,(i,j,k,OPS.index(op),OPS.index(op2)),(),r['answer']))
    if len(cohort)<20:raise ValueError('insufficient external arithmetic-qualified roots')
    major=collections.Counter(pair(T)).most_common(1)[0][0]
    result=dict(fixed_train_pair=measure([major]*len(cohort),cohort,major))
    for kind,k in [('full',25),('goal',15)]:
        ws=preds(T,cohort,kind)(k)
        result[kind]=measure(ws,cohort,major)
        result[kind]['k']=k
        result[kind]['issued_division_in_asdiv_add_subtract_multiply_slice']=sum(3 in w for w in ws)
    atomic_json(a.out,dict(route='external_operator_diagnostic',data_sha=source['source_sha256'],train_n=len(T),
        test_rows=len(cohort),pair_histogram={''.join(OPS[x] for x in k):v for k,v in collections.Counter(pair(cohort)).items()},
        metrics=result,limitation='prior VM-Math exposure to source; frozen k selected on GSM development; author formulas checked arithmetically only; ASDiv no training or redistribution'))
if __name__=='__main__':main()
