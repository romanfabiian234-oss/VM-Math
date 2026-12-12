"""Auxiliary role-family losses over the exact two-variable function class.
The joint class-level loss is unchanged. Omitting the auxiliary CE never
removes the learned family scores from the main forward or inference path.
"""
import torch
import d12xa_reference as R
S=R.S;pack=R.pack;residual=R.residual;B=S.B
MODES=('observed','omit','mask','uniform','marginal')
def family_cost(z,y,family,mode):
    F=torch.nn.functional
    if mode=='observed':return F.cross_entropy(z,y,reduction='sum')
    if mode=='omit':return z.new_zeros(())
    if mode=='mask':
        certain=family.sum(1)==1
        return F.cross_entropy(z[certain],y[certain],reduction='sum')
    if mode=='uniform':
        return -((z.log_softmax(1)*family).sum(1)/family.sum(1)).sum()
    if mode=='marginal':
        return (z.logsumexp(1)-z.masked_fill(~family,-torch.inf).logsumexp(1)).sum()
    raise ValueError('unknown family supervision')
def fit(rows,aux,target_mode):
    mode="aligned"
    data=S.tensor(rows);x=pack(rows,mode);w=S.initialize(data)
    w.append(torch.zeros(x.shape[-1],17,dtype=torch.float64,requires_grad=True))
    family=data[-1].reshape(len(rows),8,144).any(2)
    assert family.gather(1,data[-2][:,None]).all()
    opt=torch.optim.Adam(w,lr=.04)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=S.STEPS,eta_min=.0005)
    history=[]
    for _ in range(S.STEPS):
        opt.zero_grad(set_to_none=True)
        z,r=S.forward(w,data);z=z+residual(w[-1],x);target=data[-1]
        value=(z.logsumexp(1)-z.masked_fill(~target,-torch.inf).logsumexp(1)).sum()
        value=value+.35*family_cost(r,data[-2],family,target_mode)
        for n,u,q,y in aux:
            p=S.U.G.forward(u,w,n)+q@w[3]
            value=value+(p.logsumexp(1)-p.masked_fill(~y,-torch.inf).logsumexp(1)).sum()
        value=value+2*sum(v.square().sum()for v in w)
        value.backward()
        if not torch.isfinite(value):raise ArithmeticError('nonfinite')
        opt.step();sched.step();history.append(float(value.detach()))
    return [v.detach()for v in w],B.fingerprint(history)
