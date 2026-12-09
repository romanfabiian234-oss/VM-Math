"""Outcome-selected counterfactual check: change representation, not the arithmetic."""
import argparse,json
from pathlib import Path
import torch
from experiment_queue import atomic,read
from scale_specialist_v133 import features,metrics
from optuna_scale_study_v137 import model,sha

SCENARIOS=[
 'Out of 60 indicator lights, 18 failed the initial test.',
 'A botany survey found 21 native plants in 84 plots.',
 'The class answered 12 of 30 questions correctly.',
 'Ninety of the 150 calls arrived during the first hour.',
 'Thirty-seven books were returned out of 100 borrowed.',
 'Of 45 sampled packages, 9 were below the target weight.',
 'Reviewers accepted 56 of 80 proposals.',
 'A baker sold 44 loaves out of 55.',
 'Six of 24 runners finished within twenty minutes.',
 'The sink filter caught 128 of 160 test particles.',
 'A venue sold 72 of its 120 passes.',
 'The garden plan allocated 15 of 50 beds to seedlings.',
]
FORMS=[
 ('Report the share as a unitless decimal, not a percentage.','Report the same share as a percentage, not a unitless decimal.'),
 ('Give the ratio on a scale from zero to one.','Give the ratio on a scale from zero to one hundred.'),
 ('Use the decimal fraction for your answer.','Use percent notation for your answer.'),
 ('Write the result as a fraction of one, without a percent sign.','Write the result with a percent sign.'),
]
def main(a):
    torch.set_num_threads(a.threads)
    receipt=read(a.state/'v137-comparison'/'result.json')
    arm='tpe' if receipt['choose_tpe'] else 'random'
    root=a.state/f'v137-optuna-{arm}'
    best=read(root/'wave2.json')['best']; w=root/f"best-{best['slot']}.pt"
    if sha(w)!=best['weights_sha256']:raise ValueError('changed selected weights')
    net=model(best['params']).eval();net.load_state_dict(torch.load(w,weights_only=True))
    rows=[(f'{q} {s}',i,None) for q in SCENARIOS for u in FORMS for i,s in enumerate(u)]
    x,y=features(rows)
    with torch.inference_mode():
        pred=net(x).squeeze(-1)>0
    d=metrics(pred,y);d['pairs_both_right']=int(pred.eq(y.bool()).reshape(-1,2).all(1).sum())
    atomic(a.out,dict(selected_arm=arm,pairs=len(rows)//2,metrics=d,
        by_rule=[metrics(pred.reshape(-1,4,2)[:,k,:].flatten(),y.reshape(-1,4,2)[:,k,:].flatten()) for k in range(len(FORMS))],
        scope='synthetic paired representation instruction checks; no math-program or full-answer grading'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--state',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    main(p.parse_args())
