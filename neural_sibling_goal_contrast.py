"""Training-only likelihood of two distinct first actions over shared fact slots."""
import torch
import torch.nn.functional as F


def first_score(op,cube,gold,left,right):
    """Joint log P(op) + log P(allowed operand pair | op) at the initial action."""
    if op.ndim!=2 or op.shape[-1]!=5 or cube.ndim!=4 or cube.shape[1]!=4:
        raise ValueError("unexpected first action score dimensions")
    if not bool(((gold>=0)&(gold<4)).all()):
        raise ValueError("goal contrast cannot include STOP or missing operators")
    if left.shape!=right.shape or left.ndim!=2 or left.shape[0]!=op.shape[0]:
        raise ValueError("invalid explicit binding")
    k=cube.shape[-1]
    if left.shape[-1]!=k or cube.shape[-2]!=k:
        raise ValueError("pointer bank shape mismatch")
    choice=cube[torch.arange(len(op),device=op.device),gold]
    mask=left[:,:,None]&right[:,None,:]
    symmetric=((gold==0)|(gold==2))[:,None,None]
    mask=(mask|(symmetric&mask.transpose(-1,-2))) & (choice>-9000)
    if not bool(mask.flatten(1).any(-1).all()):
        raise ValueError("source points outside first-step visible slots")
    row=choice.flatten(1)
    p=row.masked_fill(~mask.flatten(1),-1e4).logsumexp(-1)-row.logsumexp(-1)
    return op.log_softmax(-1).gather(1,gold[:,None]).squeeze(1)+p


def pair_likelihood(op,cube,goals,flip_goals,*,margin=.5):
    """Contrast both directions; only verified different goals from the same story."""
    if not 0<=margin<=1 or len(op)%2:
        raise ValueError("invalid paired supervision")
    g,l,r=goals;h,k,m=flip_goals
    if not (torch.equal(g[::2],h[1::2]) and torch.equal(g[1::2],h[::2])):
        raise ValueError("wrong sibling operator pairing")
    for x,y in ((l,k),(r,m)):
        if not torch.equal(x[::2],y[1::2]) or not torch.equal(x[1::2],y[::2]):
            raise ValueError("wrong sibling operand pairing")
    good=first_score(op,cube,*goals)
    sibling=first_score(op,cube,*flip_goals)
    return F.softplus(margin+sibling-good).mean()
