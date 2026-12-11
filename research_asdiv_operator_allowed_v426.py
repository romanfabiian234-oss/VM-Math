"""Fair known-domain operator prior: legal operations are defined by the evaluator, not labels."""
import argparse, collections
import numpy as np
from research_gsm_role_margin_v416 import atomic_json,panels,TOKEN,OPS
from research_gsm_operator_retrieval_v423 import matrices,measure,pair
from vm_asdiv_strict_two_step_evaluation import feasibility

def main():
    p=argparse.ArgumentParser()
    for k in ('asdiv','train','test','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    meta,rows=feasibility(a.asdiv,a.train,a.test)
    train=panels(a.train,a.test,read_held=False)[0][0]
    cohort=[]
    for r in rows:
        tokens=tuple('<n>' if t.isascii() and t.isdigit() else t for t in TOKEN.findall(r['text'].lower().replace('’',"'")))
        i,o,j,p,k=r['plan']
        cohort.append((tokens,(i,j,k,OPS.index(o),OPS.index(p)),(),r['answer']))
    trainlabels=pair(train)
    eligible=[i for i,p in enumerate(trainlabels) if 3 not in p]
    major=collections.Counter(trainlabels[i] for i in eligible).most_common(1)[0][0]
    res=dict(train_allowed_majority=measure([major]*len(cohort),cohort,major))
    for kind,k in [('full',25),('goal',15)]:
        joint=matrices(train,cohort,kind)[:,eligible]
        ranked=np.argsort(-joint,axis=-1,kind='stable')
        predicted=[]
        for row,ranks in enumerate(ranked):
            votes=collections.Counter()
            for j in ranks[:k]:
                votes[trainlabels[eligible[j]]]+=joint[row,j]+1e-6
            predicted.append(votes.most_common(1)[0][0])
        stats=measure(predicted,cohort,major); stats['delta_vs_baseline']=stats['exact']-res['train_allowed_majority']['exact']
        stats['predicted_wins']=sum(g!=major and v==g for v,g in zip(predicted,pair(cohort)))
        stats['predicted_losses']=sum(g==major and v!=g for v,g in zip(predicted,pair(cohort)))
        res[kind]=stats
    atomic_json(a.out,dict(route='allowed_scope_diagnostic',test_rows=len(cohort),authorized_ops='+-*',
        allowed_training_examples=len(eligible),majority=''.join(OPS[x] for x in major),metrics=res))
if __name__=='__main__':main()
