"""Paired physical-pointer ranking objective, used only during training."""
import torch
from torch.nn.functional import softplus


def counterfactual_pointer_margin(logits, labels, pairs, *, margin=0.7):
    """For each true RAW-to-RAW switch, enforce both directions independently.

    The checkpoint receives no alternate prompt at inference. Pair indices refer
    to original and meaning-reversed rows that differ at a supervised choice.
    Return an exact zero with no affected targets, never a fake example count.
    """
    if not isinstance(pairs, torch.Tensor) or pairs.ndim!=2 or pairs.shape[-1]!=2 or pairs.dtype!=torch.long:
        raise ValueError('pairs must be distinct row indices')
    left=logits['left_logits'];batch,steps,width=left.shape;raw=width-4
    if not 1<=raw<=16 or not 0<margin<=2:raise ValueError('bad raw capacity or margin')
    pairs=pairs.to(left.device)
    if pairs.numel() and ((pairs<0).any() or (pairs>=batch).any() or pairs.unique().numel()!=pairs.numel()):
        raise ValueError('a row can occur in at most one pair')
    i,j=pairs.unbind(1)
    valid=logits['candidate_mask']
    if valid.shape!=left.shape or valid.dtype!=torch.bool:raise ValueError('wrong candidate mask')
    losses=[];total=0
    for side in ('left','right'):
        values=logits[side+'_logits'];target=labels[side].to(values.device)
        if values.shape!=left.shape or target.shape!=(batch,steps):raise ValueError('mismatched targets')
        a,b=target[i],target[j]
        keep=(a!=b)&(a>=0)&(b>=0)&(a<raw)&(b<raw)
        if not keep.any():continue
        pair_index,t=keep.nonzero(as_tuple=True)
        u,v=i[pair_index],j[pair_index];x,y=a[keep],b[keep]
        if not (valid[u,t,x]&valid[v,t,x]&valid[u,t,y]&valid[v,t,y]).all():
            raise ValueError('labelled physical candidate not available in both prompts')
        d1=values[u,t,x]-values[u,t,y];d2=values[v,t,y]-values[v,t,x]
        total+=int(2*d1.numel())
        losses.extend((softplus(margin-d1),softplus(margin-d2)))
    return (torch.cat(losses).mean(),total) if total else (left.sum()*0,0)
