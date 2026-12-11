"""Frozen lexical transfer and threshold/cue artifact audit on UMWP."""
import argparse,collections,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research_umwp_answerability_v446 import SHA,words,positions
from research_umwp_author_witness_v448 import data
from research_umwp_goal_scope_fit_v453 import select,mask,bags,summarize
from experiment_queue import atomic
# Specified independently of scores; erased tokens can carry real semantic content.
VAGUE={'some','several','many','more','less','fewer','greater','approximately','about','around','roughly',
       'nearly','almost','at','least','most','over','under','than','unknown','just','few'}

def model(T):
    n=nn.Linear(4096,1);nn.init.zeros_(n.weight);nn.init.zeros_(n.bias)
    x,y=bags(T,4096)
    o=torch.optim.LBFGS(n.parameters(),lr=1.,max_iter=60,line_search_fn='strong_wolfe')
    def f():
        o.zero_grad()
        loss=F.binary_cross_entropy_with_logits(n(x).squeeze(1),y)+.003*n.weight.square().sum()
        loss.backward();return loss
    o.step(f);return n
def rank(n,rows):
    with torch.inference_mode():return n(bags(rows,4096)[0]).squeeze(1)
def sweep(logit,raw):
    scores=sorted(set(float(x) for x in logit))
    cuts=[(a+b)/2 for a,b in zip(scores,scores[1:])]+[scores[0]-1,scores[-1]+1,0.]
    return max(cuts,key=lambda t:(summarize(logit,raw,t)['both_correct'],-abs(t)))
def erased(rows):
    return [(i,tuple(tuple(t for t in s if t not in VAGUE) for s in p),c) for i,p,c in rows]

def main():
    p=argparse.ArgumentParser()
    for k in ('source','admit','controls','witness','gsm','out'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    src={r['id']:r for r in data(a.source,SHA,True)}
    admit=json.loads(Path(a.admit).read_text());controls=json.loads(Path(a.controls).read_text())
    wb=json.loads(Path(a.witness).read_text());gb=json.loads(Path(a.gsm).read_text())
    T,D,ext,_=select(src,admit,controls);n=model(T)
    dd=rank(n,D);t=sweep(dd,D)
    ext_out={}
    for k,rr in ext.items():
        z=rank(n,rr)
        et=sweep(z,rr); erased_z=rank(n,erased(rr))
        ext_out[k]=dict(dev_selected=summarize(z,rr,t),oracle_threshold=summarize(z,rr,et),threshold=et,
                        marker_masked_at_same_threshold=summarize(erased_z,rr,t))
    y=[r['id'] for r in controls['reviewed_exact_controls']]
    z=[r['id'] for r in wb['records']]+[r['edited_id'] for r in gb['witnesses']]
    assert len(y)==9 and len(z)==10
    def as_rows(ids):
        ans=[]
        for i in ids:
            tx=words(src[i]['question']);m=mask(tx)
            ans.append((i,(m,m),(True,True)))
        return ans
    a1=rank(n,as_rows(y))[::2];a2=rank(n,as_rows(z))[::2]
    atomic(Path(a.out),dict(route='lexical_calibration_and_marker_ablation',
        dev_n=len(D),dev_cut=t,dev=summarize(dd,D,t),external=ext_out,
        human_controls=dict(answerable_n=len(y),underdetermined_n=len(z),
            false_refusals=int((a1>=t).sum()),correct_refusals=int((a2>=t).sum())),
        caution='Source threshold oracle uses held labels and is reported only as an unattainable diagnostic, never as deployment quality. Removing words may remove actual semantic evidence, so differences do not prove cheating.'))
if __name__=='__main__':main()
