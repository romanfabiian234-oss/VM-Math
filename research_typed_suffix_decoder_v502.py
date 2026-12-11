"""Learn approximate prefix states, execute a fixed physical suffix transition."""
import argparse,json
from pathlib import Path
from time import time
import torch
from torch import nn
from torch.nn import functional as F
from experiment_queue import atomic
from research_latent_frontier_continuation_v501 import make,tensors

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(8,60),nn.GELU(),nn.Linear(60,38),nn.GELU(),nn.Linear(38,2))
    def forward(self,x):
        a,b=x[:,0],x[:,1]
        return self.net(torch.cat([a,b],-1)),self.net(torch.cat([b,a],-1))

def physical(z,third,snap=False):
    # Inverse scales from V501. Nonnegative finish and absolute accrued penalty.
    fr=z[:,0].clamp_min(0)*24;pr=z[:,1].clamp_min(0)*160
    if snap:fr,pr=fr.round(),pr.round()
    d,r,u,w=(third[:,0]*8,third[:,1]*16,third[:,2]*24,third[:,3]*8)
    return pr+w*(torch.maximum(fr,r)+d-u).clamp_min(0)

def measure(m,x,y,a,b,r,mode):
    with torch.inference_mode():
        u,v=m(x)
        if mode=='oracle':u,v=a,b
        du=physical(u,x[:,2],mode=='snapped')-physical(v,x[:,2],mode=='snapped')
        z=torch.where(du<-.5,0,torch.where(du>.5,2,1))
        ok=z==y
        # A useful screened subset: prediction flips on a small change of hidden state.
        agree=physical(u,x[:,2],True)-physical(v,x[:,2],True)
        snap=torch.where(agree<-.5,0,torch.where(agree>.5,2,1))
        return dict(correct=int(ok.sum()),n=len(y),reversal_ok=int(ok[r].sum()),reversal_n=int(r.sum()),
                    ties_ok=int(ok[y==1].sum()),ties_n=int((y==1).sum()),snap_agreement=int((snap==z).sum()))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);R=torch.Generator().manual_seed(a.seed+113)
    used=set();X,Y,A,B,W=tensors(make(111,'in',2400,used))
    held={'held_in':tensors(make(192,'in',900,used)),'new_goals':tensors(make(293,'goals',900,used)),
       'wider_numbers':tensors(make(394,'wide',900,used)),'reversal_only':tensors(make(495,'in',420,used,True))}
    models={'physical_aux':Encoder(),'physical_aux_and_margin':Encoder()}
    models['physical_aux_and_margin'].load_state_dict(models['physical_aux'].state_dict())
    optim={k:torch.optim.AdamW(m.parameters(),lr=.002) for k,m in models.items()}
    t=time()
    for i in range(a.steps):
        inds=torch.randint(0,len(X),(64,),generator=R);xx=X[inds];aa=A[inds];bb=B[inds]
        for k,net in models.items():
            o=optim[k];o.zero_grad(set_to_none=True);u,v=net(xx)
            loss=F.mse_loss(u,aa)+F.mse_loss(v,bb)
            if k=='physical_aux_and_margin':
                true=(physical(aa,xx[:,2])-physical(bb,xx[:,2]))/160
                pred=(physical(u,xx[:,2])-physical(v,xx[:,2]))/160
                loss=loss+.45*F.smooth_l1_loss(pred,true)
            loss.backward();o.step()
        if i+1 in (500,1000,1500,a.steps):print(json.dumps({'step':i+1,'elapsed_s':time()-t}),flush=True)
    scores={}
    for k,net in models.items():
        scores[k]={name:{mode:measure(net,*rows,mode) for mode in ('free','snapped','oracle')} for name,rows in held.items()}
        assert all(rec['oracle']['correct']==rec['oracle']['n'] for rec in scores[k].values())
    atomic(a.out,dict(route='typed_suffix_from_learned_partial_state',seed=a.seed,steps=a.steps,test_results=scores,
       notes='Same already inspected synthetic panel as V501 so exploratory only. Oracle exact computed arithmetic is verified and not learned performance. No use of human test labels. Snapping verified nominal objective discretization, not threshold tuned.'))
if __name__=='__main__':main()
