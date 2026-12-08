"""Four-parameter monotone calibration of learned [-,0,+] sign logits."""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F

IDENTITY={"nonzero_slope":1.,"nonzero_offset":0.,
          "positive_slope":1.,"positive_offset":0.}
KEYS=tuple(IDENTITY)


def _evidence(logits):
    t=torch.as_tensor(logits)
    if t.ndim==0 or t.shape[-1]!=3 or not t.is_floating_point() or not torch.isfinite(t).all():
        raise ValueError("expected finite floating [-,0,+] logits")
    a,z,b=t.to(dtype=torch.float64).unbind(-1)
    nz=torch.logaddexp(a,b)-z
    po=b-a
    if not torch.isfinite(nz).all() or not torch.isfinite(po).all():
        raise ValueError("sign evidence outside finite numeric range")
    return t,nz,po


def _logprobs(nonzero,positive):
    log_nz=F.logsigmoid(nonzero)
    return torch.stack((log_nz+F.logsigmoid(-positive),F.logsigmoid(-nonzero),
                        log_nz+F.logsigmoid(positive)),-1)


def _parameters(params):
    vals=[]
    for k in KEYS:
        x=params[k]
        if isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x):
            raise ValueError("calibration parameters must be finite scalars")
        if k.endswith("_slope") and x<=0:
            raise ValueError("calibration slopes must be positive")
        vals.append(float(x))
    return vals


@torch.no_grad()
def apply(logits,params):
    """Apply baked calibration without gradients or checking any targets."""
    t,n,p=_evidence(logits)
    a,b,c,d=_parameters(params)
    if (a,b,c,d)==(1.,0.,1.,0.):
        native=t.log_softmax(-1)
        if torch.isfinite(native).all():
            return native
    n=n*a+b
    p=p*c+d
    if not torch.isfinite(n).all() or not torch.isfinite(p).all():
        raise ValueError("calibrated evidence outside finite numeric range")
    result=_logprobs(n,p)
    if not torch.isfinite(result).all():
        raise ValueError("calibration produced nonfinite log probabilities")
    cast=result.to(t.dtype)
    # At extreme input magnitudes, retain the finite double rather than
    # silently overflow a representable normalized log-probability in FP64.
    return cast if torch.isfinite(cast).all() else result


@torch.inference_mode(False)
@torch.enable_grad()
def fit(logits,labels,*,labels_signed=True,l2=.01,max_iters=80):
    """Fit on caller-supplied development rows only; parameters are JSON scalars."""
    if (type(labels_signed) is not bool or type(l2) not in (int,float)
            or not math.isfinite(l2) or l2<=0 or type(max_iters) is not int
            or not 1<=max_iters<=200):
        raise ValueError("invalid calibration configuration")
    x=torch.as_tensor(logits).detach().cpu().clone()
    _,n,p=_evidence(x)
    y=torch.as_tensor(labels).detach().cpu().clone()
    if (y.shape!=x.shape[:-1] or not y.numel() or y.dtype==torch.bool
            or y.is_floating_point() or y.is_complex()):
        raise ValueError("labels must be integer and match all sign-logit rows")
    y=y.long()+(1 if labels_signed else 0)
    if not ((0<=y)&(y<3)).all():
        raise ValueError("labels outside requested signed/class encoding")
    n,p,y=n.reshape(-1),p.reshape(-1),y.reshape(-1)
    theta=torch.zeros(4,dtype=torch.float64,requires_grad=True)
    opt=torch.optim.LBFGS([theta],lr=.5,max_iter=max_iters,line_search_fn="strong_wolfe",
                           tolerance_grad=1e-10,tolerance_change=1e-12)
    def decode():
        a,c=theta[[0,2]].clamp(-6,6).exp()
        return a,theta[1],c,theta[3]

    def objective():
        a,b,c,d=decode()
        logprobs=_logprobs(a*n+b,c*p+d)
        return F.nll_loss(logprobs,y),logprobs

    calls=0
    def closure():
        nonlocal calls
        opt.zero_grad(set_to_none=True)
        nll,_=objective()
        total=nll+l2*theta.square().mean()
        if not torch.isfinite(total):
            raise ValueError("nonfinite calibration objective")
        total.backward()
        calls+=1
        return total

    base=_logprobs(n,p)
    nll0=float(F.nll_loss(base,y))
    opt.step(closure)
    nll1,post=objective()
    vals=[float(t.detach()) for t in decode()]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("optimizer produced nonfinite parameters")
    ret=dict(zip(KEYS,vals))
    ret.update(rows=int(y.numel()),label_counts=torch.bincount(y,minlength=3).tolist(),
               labels_signed=labels_signed,l2=float(l2),max_iters=max_iters,
               closure_calls=calls,identity_nll=nll0,fitted_nll=float(nll1.detach()),
               identity_accuracy=float((base.argmax(-1)==y).double().mean()),
               fitted_accuracy=float((post.argmax(-1)==y).double().mean()))
    return ret
