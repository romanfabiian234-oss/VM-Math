"""Train the actual second action without teacher-forcing its first action."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from neural_gsm8k_two_step_planner import OPS


def continuation_targets(plans):
    """Physical five-field plans or row dictionaries; None is unsupervised."""
    ptr=[];op=[]
    for row in plans:
        p=row["plan"] if isinstance(row,dict) else row
        if p is None:
            ptr.append(-1);op.append(-1);continue
        if not isinstance(p,(tuple,list)) or len(p)!=5:
            raise ValueError("expected a five-field authentic plan")
        a,x,b,y,c=p
        if (any(type(i) is not int or i<0 for i in (a,b,c)) or len({a,b,c})!=3
                or x not in OPS or y not in OPS):
            raise ValueError("invalid operator or reused physical source")
        ptr.append(c);op.append(OPS.index(y))
    return {"operand2":torch.tensor(ptr,dtype=torch.long),"op2":torch.tensor(op,dtype=torch.long)}


def continuation_loss(logits,plans_or_targets,*,num_mask=None,row_mask=None):
    """Mean of operand2 and op2 CE on the actual unforced predicted history."""
    p,o=logits["operand2"],logits["op2"]
    if (not isinstance(p,torch.Tensor) or not isinstance(o,torch.Tensor)
            or p.ndim!=2 or o.shape!=(len(p),len(OPS))
            or not p.is_floating_point() or not o.is_floating_point() or p.device!=o.device):
        raise ValueError("invalid continuation logit shapes")
    pack=plans_or_targets if isinstance(plans_or_targets,dict) else continuation_targets(plans_or_targets)
    ptr,op=[pack[k].to(p.device) for k in ("operand2","op2")]
    if any(t.dtype!=torch.long or t.shape!=(len(p),) for t in (ptr,op)):
        raise ValueError("invalid continuation label shape/type")
    active=(ptr!=-1)&(op!=-1)
    if row_mask is not None:
        if row_mask.shape!=(len(p),) or row_mask.dtype!=torch.bool:
            raise ValueError("invalid row mask")
        scope=row_mask.to(p.device)
    else:
        scope=torch.ones_like(active)
    if ((ptr==-1)^(op==-1))[scope].any():
        raise ValueError("one-step continuation requires both labels or neither")
    use=active&scope
    if num_mask is None:
        possible=p.detach()>-1e8
    else:
        if num_mask.shape!=p.shape or num_mask.dtype!=torch.bool:
            raise ValueError("invalid numeric candidate mask")
        possible=num_mask.to(p.device)
    n=int(use.sum())
    base={"rows":len(p),"supervised_rows":n,"excluded_rows":len(p)-n,
          "operand2_exact":0,"op2_exact":0,"joint_exact":0,
          "operand2_ce":0.,"op2_ce":0.,"loss":0.,"teacher_forced_first_action":False}
    if not n:
        return p.reshape(-1)[:0].sum()+o.reshape(-1)[:0].sum(),base
    a,b=ptr[use],op[use]
    if not ((0<=a)&(a<p.shape[1])&(0<=b)&(b<len(OPS))).all():
        raise ValueError("continuation truth outside physical source or operator range")
    m=possible[use]
    if not m.gather(1,a[:,None]).all():
        raise ValueError("continuation target is padding or outside permitted physical sources")
    p0=p[use];o0=o[use]
    if not torch.isfinite(p0[m]).all() or not torch.isfinite(o0).all():
        raise ValueError("nonfinite supervised continuation predictions")
    p0=p0.masked_fill(~m,float("-inf"))
    x=F.cross_entropy(p0,a);y=F.cross_entropy(o0,b);loss=(x+y)*.5
    with torch.no_grad():
        u=p0.argmax(-1)==a;v=o0.argmax(-1)==b
        base.update(operand2_exact=int(u.sum()),op2_exact=int(v.sum()),joint_exact=int((u&v).sum()),
                    operand2_ce=float(x),op2_ce=float(y),loss=float(loss))
    return loss,base


loss=continuation_loss
