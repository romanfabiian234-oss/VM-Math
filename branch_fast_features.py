"""Batched, label-free features for selecting whether to explore a second plan."""
from math import log

import numpy as np
import torch

from learned_trace_planner import LIMIT,MENTIONS
from neural_first_branch import CORE,_proposals,pack
from train_constant_planner import batch


def fast_features(logits,left,right,program,pair):
    x=torch.as_tensor(program,dtype=torch.long,device=logits.device)
    o,l,r=x.unbind(-1)
    stop=o.eq(4)
    live=(stop.cumsum(-1)-stop.to(torch.long)).eq(0)
    active=live&~stop
    op_dist=logits.log_softmax(-1)
    op_lp=op_dist.gather(-1,o[...,None]).squeeze(-1)
    ent=-(op_dist.exp()*op_dist).sum(-1)/log(5)
    l_lp=left.log_softmax(-1).gather(-1,l[...,None]).squeeze(-1)
    r_lp=right.log_softmax(-1).gather(-1,r[...,None]).squeeze(-1)
    idx=torch.arange(len(x),device=x.device)
    first=pair[idx,o[:,0].clamp_max(3)].flatten(1).log_softmax(-1)
    slot=(l[:,0]*CORE+r[:,0]).clamp_max(CORE**2-1)
    l_lp[:,0]=first[idx,slot]
    right_used=active.clone()
    right_used[:,0]=False
    number=live.sum(1)+active.sum(1)+right_used.sum(1)
    avg=((op_lp*live).sum(1)+(l_lp*active).sum(1)+(r_lp*right_used).sum(1))/number.clamp_min(1)
    least=torch.stack((op_lp.masked_fill(~live,0.).amin(1),
                       l_lp.masked_fill(~active,0.).amin(1),
                       r_lp.masked_fill(~right_used,0.).amin(1)),1).amin(1)
    inventory=torch.arange(MENTIONS,device=x.device)
    mentioned=(((l[:,:,None]==inventory)|(r[:,:,None]==inventory))&active[:,:,None]).any(1).sum(1)
    return torch.stack((avg,least,active.sum(1)/o.shape[1],stop.any(1).float(),
                        (ent*live).sum(1)/live.sum(1).clamp_min(1),
                        mentioned/MENTIONS,op_lp[:,0],((o==3)&active).any(1).float()),1).cpu().numpy()


def first_features(o,p,alt,greedy_f):
    early=o[:,0]
    sorted_ops=early.topk(2,dim=-1).values
    op_margin=sorted_ops[:,0]-sorted_ops[:,1]
    choose=early.argmax(-1)
    idx=torch.arange(len(p),device=p.device)
    active=p[idx,choose.clamp_max(3)].flatten(1)
    best=active.topk(2,dim=-1).values
    pair_margin=(best[:,0]-best[:,1]).clamp(0,20)
    alt_op=alt[:,0]
    alt_gap=early[idx,choose]-early[idx,alt_op]
    alt_same=choose.eq(alt_op).float()
    extra=torch.stack((op_margin,pair_margin,alt_gap,alt_same),dim=-1).cpu().numpy()
    return np.concatenate((greedy_f,extra),axis=1)


@torch.inference_mode()
def measured_proposals(net,packed,gate=None,*,shared=False):
    public=[(e[0],e[1],[]) for e in packed]
    tok,pos,visible,*_=batch(public,np.arange(len(public)))
    context=net.planner_context(tok,pos,visible) if shared else None
    if shared:
        g,l,r,cube=net.rollout_context(context,visible,LIMIT,with_cube=True,first_cube_only=True)
    else:
        g,l,r,cube=net(tok,pos,visible,LIMIT,with_cube=True)
    pairs=cube[:,0,:,:CORE,:CORE]
    alt,has=_proposals(g[:,0],pairs,l[:,0].argmax(-1),r[:,0].argmax(-1))
    first=pack(g,l,r)
    fa=fast_features(g,l,r,first,pairs)
    gate_inputs=first_features(g,pairs,alt,fa)
    if gate is not None:
        has=has&torch.from_numpy(np.asarray(gate(gate_inputs),dtype=bool))
    selected=has.nonzero(as_tuple=True)[0]
    branch=[list(p) for p in first]
    fb=fa.copy()
    if len(selected):
        if shared:
            sub=tuple(q[selected] if q is not None else None for q in context)
            csr=(g[selected,0],l[selected,0],r[selected,0])
            o,a,b=net.rollout_context(sub,visible[selected],LIMIT,first_action=alt[selected],cached_first=csr)
        else:
            o,a,b=net(tok[selected],pos[selected],visible[selected],LIMIT,first_action=alt[selected])
        other=pack(o,a,b)
        for k,move in enumerate(alt[selected].tolist()):
            other[k][0]=tuple(move)
        si=selected.tolist()
        for i,p in zip(si,other,strict=True):
            branch[i]=p
        fb[si]=fast_features(o,a,b,other,pairs[selected])
    return first,branch,fa,fb,gate_inputs,has.numpy()
