"""Three frozen truth-free decoders for V41 dynamic two-operation plans."""
from __future__ import annotations

from itertools import permutations

import torch

from neural_authentic_pair_op_v41 import expected_pair_logits
from neural_mixed_depth_story_v30 import choose_dynamic
from neural_three_step_story_recurrent import OPS

_MODES={"greedy","joint","pair"}
_PAIR_COEFFICIENT=.5


def _blank(mode,reason,status="refused"):
    return dict(mode=mode,status=status,reason=reason,plan=None,physical_numeric_slots=None,
                physical_candidate_triples=0,combinations_scored=0,candidates=[],
                predicted_depth=None,actual_steps=None)


def _head(logits,key):
    t=logits[key]
    if not isinstance(t,torch.Tensor) or t.ndim!=2 or len(t)!=1 or not t.is_floating_point():
        raise ValueError("decoder expects one episode of finite floating logits")
    if not torch.isfinite(t).all():
        raise ValueError("nonfinite planner head")
    return t.detach()


@torch.inference_mode()
def decode(logits,num_count=None,*,mode="greedy",neutral_pair=False):
    """Decode one real dynamic receipt without gold or arithmetic input.

    neutral_pair toggles a zero-against-fixed-.5 diagnostic, never a search.
    The legal triple list is identical across the three decoding policies.
    """
    if mode not in _MODES:
        raise ValueError("decoder mode must be greedy, joint or pair")
    if type(neutral_pair) is not bool:
        raise ValueError("neutral_pair must be boolean")
    z=_blank(mode,"missing_dynamic_depth_receipt","invalid")
    steps,d=logits.get("runtime_steps"),logits.get("predicted_depth")
    z.update(predicted_depth=d,actual_steps=steps)
    if type(steps) is not int or type(d) is not int or steps!=d or d not in (2,3):
        return z
    depth=_head(logits,"depth_logits")
    if depth.shape!=(1,2) or int(depth[0].argmax())+2!=d:
        return {**z,"reason":"inconsistent_learned_depth_receipt"}
    if d!=2:
        return {**z,"status":"refused","reason":"actual_depth_not_two"}
    if "op3" in logits or "operand3" in logits:
        return {**z,"reason":"receipt_contains_unexecuted_third_head"}
    t=[_head(logits,k) for k in ("initial","operand1","operand2")]
    width=t[0].shape[1];n=width if num_count is None else num_count
    if any(x.shape!=(1,width) for x in t) or type(n) is not int or not 0<=n<=width:
        raise ValueError("physical candidate dimensions disagree")
    common=torch.stack([x[0]>-1e8 for x in t])
    if not torch.equal(common,common[0:1].expand_as(common)):
        raise ValueError("pointer heads do not share identical physical masks")
    # num_count may shorten padding only, never alter the actual V41 pair
    # expectation used in the original marginal op head.
    if common[0,n:].any():
        raise ValueError("declared physical count excludes visible candidates")
    ids=common[0,:n].nonzero().flatten().tolist()
    z["physical_numeric_slots"]=len(ids)
    if not 3<=len(ids)<=5:
        return {**z,"status":"refused","reason":"outside_three_to_five_candidate_domain"}
    triples=list(permutations(ids,3))
    z["physical_candidate_triples"]=len(triples)
    if mode=="greedy":
        choice=choose_dynamic(logits,num_count=n)
        return {**z,**choice,"mode":mode,
                "combinations_scored":choice["combinations_scored"]}

    first=_head(logits,"op1");second=_head(logits,"op2")
    if first.shape!=(1,len(OPS)) or second.shape!=first.shape:
        raise ValueError("wrong operator class inventory")
    correction=mode=="pair" and not neutral_pair
    if correction:
        pair=logits.get("operand_pair_operator_logits",logits.get("pair_operator_logits"))
        if (not isinstance(pair,torch.Tensor) or pair.shape!=(1,width,width,len(OPS))
                or not pair.is_floating_point() or not torch.isfinite(pair).all()):
            raise ValueError("conditional decoding needs finite ordered pair logits")
        valid=(common[0,None,:]&common[0,:,None])&~torch.eye(width,dtype=torch.bool,device=pair.device)
        if not (pair[0][valid]>-1e8).all():
            raise ValueError("learned ordered pair head masked a valid physical pair")
        expected=expected_pair_logits(t[0],t[1],pair,valid[None])[0]
        conditional=(first[0]+_PAIR_COEFFICIENT*(pair[0]-expected)).double().log_softmax(-1)
    else:
        conditional=first[0].double().log_softmax(-1)[None,None,:].expand(width,width,-1)
    tail=second[0].double().log_softmax(-1)
    v,o2=tail.max(-1);o2=int(o2)
    raw=[x[0].double().tolist() for x in t]
    logprobs=[x[0].double().masked_fill(~common[0],float("-inf")).log_softmax(-1).tolist() for x in t]
    candidates=[]
    for i,j,k in triples:
        v1,c=conditional[i,j].max(-1);o1=int(c)
        marginal=float(v)+float(v1)
        pp=logprobs[0][i]+logprobs[1][j]+logprobs[2][k]
        # Shared head normalization constants do not affect ranks. Sum raw
        # pointer scores in native ordering for bit-exact baseline tie parity.
        raw_score=sum((raw[0][i],raw[1][j],raw[2][k]))
        rank=raw_score+(float(v1) if correction else 0.)
        candidates.append((rank,(i,j,k),{"plan":[i,OPS[o1],j,OPS[o2],k],
                             "joint_log_score":pp+marginal,"pointer_log_score":pp,
                             "operator_log_score":marginal}))
    candidates.sort(key=lambda a:(-a[0],a[1]))
    ranked=[r for _,_,r in candidates]
    return {**z,"status":"selected","reason":"distinct_joint_sources","plan":ranked[0]["plan"],
            "plan_depth":2,"depth_probability":float(depth[0].softmax(-1)[0]),
            "combinations_scored":len(ranked),"candidates":ranked,
            "pair_coefficient":_PAIR_COEFFICIENT if correction else 0.}


choose=decode
