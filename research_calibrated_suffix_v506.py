"""Compare joint-state vs margin conformal intervals on fresh exact fixture families."""
import argparse,math
from pathlib import Path
from time import monotonic
import torch
from torch.nn import functional as F
from experiment_queue import atomic
from research_typed_suffix_decoder_v502 import Encoder,physical
from research_latent_frontier_continuation_v501 import make,tensors

def conformal(scores,alpha):
    rank=math.ceil((len(scores)+1)*(1-alpha))
    return float(scores.kthvalue(rank).values) if rank<=len(scores) else float('inf')

def assess(l,h,z,y,covered):
    pred=torch.where(h<0,0,torch.where(l>0,2,torch.where((l==0)&(h==0),1,-1)))
    use=pred>=0
    return dict(n=len(y),state_or_margin_covered=int(covered.sum()),margin_covered=int(((l<=z)&(z<=h)).sum()),
       decided=int(use.sum()),wrong_decisions=int((use&(pred!=y)).sum()),ties=int((y==1).sum()),
       tied_decisions=int((use&(y==1)).sum()),avg_width=float((h-l).mean()))
def run(net,rows):
    x,y,a,b,r=rows
    with torch.inference_mode():
        u,v=net(x)
    scale=torch.tensor([24,160])
    pred=torch.cat((u,v),1)*scale.repeat(2); truth=torch.cat((a,b),1)*scale.repeat(2);truth=truth.round()
    c=x[:,2];z=(physical(a,c)-physical(b,c)).round()
    m=physical(u,c)-physical(v,c)
    return pred,truth,c,z,m,y

def box(p,c,rad):
    lows=(p-rad).ceil().clamp_min(0);highs=(p+rad).floor().clamp_min(0)
    empty=(lows>highs).any(1);sc=torch.tensor([24,160])
    flo=(physical(lows[:,:2]/sc,c)-physical(highs[:,2:]/sc,c)).round()
    fhi=(physical(highs[:,:2]/sc,c)-physical(lows[:,2:]/sc,c)).round()
    flo[empty]=-1e6;fhi[empty]=1e6
    return flo,fhi
def main():
    pa=argparse.ArgumentParser();pa.add_argument('--out',type=Path,required=True);pa.add_argument('--seed',type=int,required=True)
    pa.add_argument('--threads',type=int,required=True);a=pa.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);g=torch.Generator().manual_seed(a.seed+73)
    # Reuse no verified old numeric roots. Same-distribution panels use the same label quotas and generator.
    used=set()
    for seed,mode,k,rev in ((111,'in',2400,False),(192,'in',900,False),(293,'goals',900,False),(394,'wide',900,False),(495,'in',420,True)):
        make(seed,mode,k,used,rev)
    train=tensors(make(813,'in',2300,used));scal=tensors(make(922,'in',500,used))
    c0=tensors(make(1031,'in',700,used));t0=tensors(make(1148,'in',1050,used))
    cw=tensors(make(1251,'wide',700,used));tw=tensors(make(1362,'wide',1050,used))
    X,Y,A,B,R=train; net=Encoder();opt=torch.optim.AdamW(net.parameters(),lr=.002)
    t=monotonic()
    for i in range(1900):
        k=torch.randint(0,len(X),(64,),generator=g);u,v=net(X[k]);opt.zero_grad(set_to_none=True)
        e=F.mse_loss(u,A[k])+F.mse_loss(v,B[k]);e.backward();opt.step()
    net.eval()
    size=run(net,scal)
    # Four scales from a separate fit split; shared branch scales preserve orientation.
    eps=(size[0]-size[1]).abs().reshape(-1,2)
    scale=eps.median(0).values.clamp_min(torch.tensor([.5,1.])).repeat(2)
    D={k:run(net,s) for k,s in (('in_cal',c0),('in_test',t0),('wide_cal',cw),('wide_test',tw))}
    out={}
    for ck,tk in [('in_cal','in_test'),('in_cal','wide_test'),('wide_cal','wide_test')]:
        p,z,c,d,m,y=D[ck];res=((p-z).abs()/scale).amax(1)
        pp,zz,cc,dd,mm,yy=D[tk]
        key=ck+'__'+tk;out[key]={}
        for al in (.05,.10):
            qs=conformal(res,al);qm=conformal((m-d).abs(),al)
            safe=(qm+1e-3) # outward rounding ensures no float-only certificate
            l,h=(mm-safe).ceil(),(mm+safe).floor()
            ep=(pp-zz).abs()
            lb,hb=box(pp,cc,qs*scale+1e-3)
            out[key][str(al)]={'state_q':qs,'margin_q':qm,
              'joint_state_then_physics':assess(lb,hb,dd,yy,(ep<=qs*scale+1e-3).all(1)),
              'direct_margin_interval':assess(l,h,dd,yy,((l<=dd)&(dd<=h)))}
    raw=a.out.with_suffix('.pt')
    tmp=raw.with_suffix('.tmp');torch.save({'fresh_fixture_predictions':D,'scales':scale},tmp);tmp.replace(raw)
    atomic(a.out,dict(route='fresh_joint_state_conformal',seed=a.seed,train=len(X),steps=1900,fit_elapsed_s=monotonic()-t,
      metrics=out,scales=scale.tolist(),notes='Own generated exact numeric controls. Marginal nominal coverage needs exchangeable calibration and test, not guaranteed on shifted support or among selected decisions. Shift-calibration represents a separately held labeled target-family sample, not a tuning on test. No human benchmark or model deployment.'))
if __name__=='__main__':main()
