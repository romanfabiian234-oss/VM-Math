"""Produce a single counterfactual at any one of the first three planner steps."""
import numpy as np
import torch

from branch_fast_features import fast_features
from learned_trace_planner import LIMIT,MENTIONS
from neural_first_branch import CORE,pack
from train_constant_planner import batch


def offer(operation,cube,step,trace):
    """Uses only model scores and the previously chosen path."""
    n=CORE+step
    scores=cube[:,:,:n,:n].flatten(-2)
    k=torch.as_tensor([x[step] for x in trace],dtype=torch.long,device=scores.device)
    op,l,r=k.unbind(-1)
    row=torch.arange(len(k),device=scores.device)
    alt=(scores-scores.amax(-1,keepdim=True)+operation[:,:4,None]).masked_fill(scores<=-9000,-1e8)
    same=op.lt(4)
    alt[row[same],op[same],(l*n+r)[same]]=-1e8
    comm=(op==0)|(op==2)
    alt[row[comm],op[comm],(r*n+l)[comm]]=-1e8
    peak,best=alt.flatten(1).max(-1)
    move=torch.stack((best//(n*n),best//n%n,best%n),-1)
    not_stopped=torch.as_tensor([all(z[0]!=4 for z in t[:step]) for t in trace],device=scores.device)
    logp=operation.log_softmax(-1)
    opdist=logp.exp()
    paired=scores[row,op.clamp_max(3)].topk(2).values
    feature=torch.stack((logp[row,op],logp[row,move[:,0]],(paired[:,0]-paired[:,1]).clamp(0.,20.),
                         -(opdist*logp).sum(-1),op.eq(4).float(),move[:,0].eq(op).float(),
                         (move[:,1]>=CORE).float(),(move[:,2]>=CORE).float()),1)
    return move,(peak>-1e7)&not_stopped,feature.cpu().numpy()


@torch.inference_mode()
def propose_at_steps(net,packed,which=(0,1,2),route=None):
    """Offline coverage can request three alternatives; routing executes at most one."""
    if tuple(sorted(set(which)))!=which or not which or any(j not in (0,1,2) for j in which):
        raise ValueError("bounded distinct steps required")
    public=[(e[0],e[1],[]) for e in packed]
    tok,pos,visible,*_=batch(public,np.arange(len(public)))
    context=net.planner_context(tok,pos,visible)
    g,l,r,cube,mem=net.rollout_context(context,visible,LIMIT,with_cube=True,capture_steps=which)
    base=pack(g,l,r)
    p0=cube[:,0,:,:CORE,:CORE]
    fg=fast_features(g,l,r,base,p0)
    proposals={}
    for j in which:
        move,eligible,stats=offer(g[:,j],cube[:,j],j,base)
        f=np.column_stack((fg,stats,np.full(len(base),j/2.,dtype=np.float32))).astype(np.float32)
        proposals[j]=(move,eligible,f)
    if route is not None:
        chosen=np.asarray(route({j:(eligible.cpu().numpy(),f) for j,(_,eligible,f) in proposals.items()}))
        if chosen.shape!=(len(base),) or not np.isin(chosen,[-1,*which]).all():
            raise ValueError("routing must choose at most one allowed step per row")
    else:
        chosen=None
    outs={}
    for j,(move,eligible,f) in proposals.items():
        keep=eligible if chosen is None else eligible&torch.from_numpy(chosen==j)
        ids=keep.nonzero(as_tuple=True)[0]
        programs=[list(z) for z in base]
        af=fg.copy()
        if len(ids):
            ctx=tuple(x[ids] if x is not None else None for x in context)
            start,hidden,bank,mask=mem[j]
            resume=(start,hidden[ids],bank[ids],mask[ids])
            cached=(g[ids,j],l[ids,j],r[ids,j])
            h,a,b=net.rollout_context(ctx,visible[ids],LIMIT,first_action=move[ids],
                                      cached_first=cached,resume=resume)
            suffix=pack(h,a,b)
            idx=ids.tolist()
            for k,(i,action) in enumerate(zip(idx,move[ids].tolist(),strict=True)):
                suffix[k][0]=tuple(action)
                programs[i]=base[i][:j]+suffix[k]
            o=torch.cat((g[ids,:j],h),dim=1)
            a=torch.cat((l[ids,:j],a),dim=1)
            b=torch.cat((r[ids,:j],b),dim=1)
            af[idx]=fast_features(o,a,b,[programs[i] for i in idx],p0[ids])
        outs[j]=(programs,af,f,keep.cpu().numpy())
    return base,fg,outs
