"""TRAIN-only channel and objective regression. No model fitting or forecasts."""
import d12xar_instruction_model as M
from d12xar_instruction_model import D,torch
import argparse,json,itertools
from pathlib import Path
from collections import Counter
def describe(y,x,kind):
    joint,point=M.likelihood(y,x,kind)
    assert (joint.diagonal()>0).all()
    posterior=joint/joint.sum(1,keepdim=True)
    m=(y<0).sum(1);e=((y>=0)&(x!=y)).sum(1)
    oracle=(2*e+m<3);ok=(e+1+m<3);n=(joint>0).sum(1)
    dist=(((y[:,:,None]!=x.T[None,:,:])&(y[:,:,None]>=0)).sum(1))
    assert ((dist<=e[:,None]).sum(1)[oracle]==1).all()
    assert (n[ok]==1).all()
    return dict(size=dict(Counter(n.tolist())),guaranteed=int(ok.sum()),oracle_radius=int(oracle.sum()),oracle_not_unique_channel=int(((n>1)&oracle).sum()),observed_error=int(e.sum()),
        total_erasures=int(m.sum()),all_hidden=int((m==9).sum()),unique=int((n==1).sum()),
        top=int((posterior.argmax(1)==torch.arange(len(y))).sum()),true_p=posterior.diagonal().mean().item(),
        true_nll=-posterior.diagonal().log().mean().item(),
        brier=((posterior-torch.eye(len(y)))**2).sum(1).mean().item(),
        histogram=dict(Counter(str((a,b))for a,b in zip(e.tolist(),m.tolist()))))
def run(out,t):
    M.setup(t)
    reports=[]
    for seed in D.SEEDS:
        q=M.pin(out.parent,seed)
        t=M.steps(q);n=len(q['train'])
        assert t.shape==(192,n,2,8)
        assert sum(len(set(s))for s in zip(*q['texts']))==1920
        assert all(len(set(Counter(s).values()))==1 for s in zip(*q['texts']))
        x=M.symbols(q['train'])
        info={}
        for kind in ['full','mcar','mnar','blind','mask']:
            y=torch.tensor([e[kind if kind in('full','mcar')else'mnar']for e in q['evidence']])
            if kind=='mask':
                l=M.likelihood(y,x,'mask')[0]
                assert (l.diagonal()>0).all()
                info[kind]={'unique':int(((l>0).sum(1)==1).sum()),'true_p':(l/l.sum(1,keepdim=True)).diagonal().mean().item()}
            else:info[kind]=describe(y,x,'mcar'if kind=='blind'else kind)
        # Roundtrip: zero visible responses MCAR yields equal weights,
        # clean full words impossible under exactly one latent corruption.
        assert not M.likelihood(x,x,'full')[0].any()
        empty=M.likelihood(torch.full_like(x,-1),x,'mcar')[0]
        assert torch.allclose(empty,torch.full_like(empty,.4**9))
        # A coherent shift to a different latent plan gives that wrong plan,
        # even if that plan's own channel has exactly one substitution.
        a=M.evidence(q,'full_group')[1].roll(1,dims=0)
        assert (torch.isfinite(a).sum(1)==1).all()and torch.isneginf(a.diagonal()).all()
        # Candidate-independent offset: gradients clean = gradients full.
        logits=torch.arange(n*n,dtype=torch.float32).reshape(n,n).remainder(11).requires_grad_(True)
        grads={}
        for arm in D.ARMS:
            loss=M.criterion(logits,*M.evidence(q,arm))
            g,=torch.autograd.grad(loss,logits)
            assert torch.isfinite(g).all()
            grads[arm]=g
        assert torch.equal(grads['clean'],grads['full_group'])
        reports.append(dict(seed=seed,channel=info,full_clean_grad='bit_equal'))
    return dict(route='instruction-channel-confirmation',source_sha=D.sha(__file__),
      model_sha=D.sha(M.__file__),data=M.DATA,params=sum(p.numel()for p in M.Net().parameters()),
      train_only=True,controls=['impossible','empty','coherent_wrong','full_grad'],records=reports)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int);args=p.parse_args()
    r=run(args.out,args.threads)
    with args.out.open('x')as f:json.dump(r,f,sort_keys=True,indent=1)

