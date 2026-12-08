"""One alternative first action, then an independent recurrent continuation."""
from collections import Counter
from math import log

import numpy as np
import torch

from learned_gsm_baseline import Q,UNK,tokens
from learned_trace_planner import LIMIT,MENTIONS,WORDS
from neural_trace_corpus import mentions
from train_constant_planner import CORE,batch


def encode_examples(rows,vocab):
    words={w:i for i,w in enumerate(vocab)}
    prep=[]
    excluded=[]
    for i,row in enumerate(rows):
        q=row["question"]
        found=mentions(q,words=True)
        t=[Q,*[words.get(w,UNK) for w in tokens(q)]]
        pos=[1+len(tokens(q[:l])) for (l,_),_ in found]
        if not 1<=len(found)<=MENTIONS or len(t)>WORDS or max(pos)>=len(t):
            excluded.append(i)
            continue
        prep.append((i,(t,pos,[]),tuple(v for _,v in found)))
    return prep,excluded


def _proposals(op,score,arg_l,arg_r):
    """Preserve greedy; rank only the distinct fallbacks by relative margins."""
    b,_,n,_=score.shape
    if n!=CORE:
        raise ValueError("alternative must exclude the first unavailable register")
    idx=torch.arange(b)
    greedy=op.argmax(-1)
    candidate=score.reshape(b,4,n*n)
    rp=candidate-candidate.amax(-1,keepdim=True)
    ro=(op-op.amax(-1,keepdim=True))[:,:4]
    # Relative-to-best pair score per operation avoids penalizing operators
    # for exposing more plausible operands, unlike joint normalization.
    valid=candidate.gt(-9000)
    value=(ro[:,:,None]+rp).masked_fill(~valid,-1e8)
    a=arg_l
    r=arg_r
    same_action=(greedy<4)
    value[idx[same_action],greedy[same_action],(a*n+r)[same_action]]=-1e8
    comm=(greedy==0)|(greedy==2)
    value[idx[comm],greedy[comm],(r*n+a)[comm]]=-1e8
    best=value.flatten(1).argmax(-1)
    move=torch.stack((best//(n*n),(best//n)%n,best%n),-1)
    alternative=value.flatten(1).amax(-1)>-1e7
    return move,alternative


def features(logits,left,right,program,first_pair):
    """Features available without executing either candidate or reading labels."""
    eps=1e-9
    b,s=logits.shape[:2]
    accum=[]
    for i,trace in enumerate(program):
        vals=[]
        posterior=[]
        step_count=0
        used=set()
        stopped=False
        for j,(o,l,r) in enumerate(trace):
            lo=logits[i,j].log_softmax(-1)
            vals.append(float(lo[o]))
            op_p=lo.exp()
            posterior.append(float(-(op_p*lo).sum())/log(5))
            if o==4:
                stopped=True
                break
            step_count+=1
            used.update(k for k in (l,r) if k<MENTIONS)
            if j==0:
                flat=first_pair[i,o].flatten().log_softmax(-1)
                vals.append(float(flat[l*CORE+r]))
            else:
                vals.extend((float(left[i,j].log_softmax(-1)[l]),
                             float(right[i,j].log_softmax(-1)[r])))
        accum.append((sum(vals)/len(vals),min(vals),float(step_count)/s,float(stopped),
                      sum(posterior)/len(posterior),len(used)/MENTIONS,
                      float(logits[i,0].log_softmax(-1)[trace[0][0]]),
                      float(any(o==3 for o,_,_ in trace[:step_count]))))
    return np.asarray(accum,np.float32)


def pack(logits,lp,rp):
    return [list(zip(*z,strict=True)) for z in zip(
        logits.argmax(-1).tolist(),lp.argmax(-1).tolist(),rp.argmax(-1).tolist(),strict=True)]


@torch.inference_mode()
def propose(net,packed):
    """Inputs are question tokens and visible slots. Labels are not accepted."""
    public=[(item[0],item[1],[]) for item in packed]
    tok,pos,visible,*_=batch(public,np.arange(len(public)))
    g,l,r,cube=net(tok,pos,visible,LIMIT,with_cube=True)
    pairs=cube[:,0,:,:CORE,:CORE]
    alt,has=_proposals(g[:,0],pairs,l[:,0].argmax(-1),r[:,0].argmax(-1))
    first=pack(g,l,r)
    selected=has.nonzero(as_tuple=True)[0]
    branch=[list(t) for t in first]
    fa=features(g,l,r,first,pairs)
    fb=fa.copy()
    if len(selected):
        o,a,b=net(tok[selected],pos[selected],visible[selected],LIMIT,first_action=alt[selected])
        other=pack(o,a,b)
        for k,move in enumerate(alt[selected].tolist()):
            other[k][0]=tuple(move)
        for k,i in enumerate(selected.tolist()):
            branch[i]=other[k]
        fb[selected.tolist()]=features(o,a,b,other,pairs[selected])
    return first,branch,fa,fb,has.tolist()


def same_reference(program,reference):
    """Offline structural match only, allowing commutative swaps."""
    for (o,i,j),(g,ls,rs) in zip(program,reference):
        if o!=g or not((i in ls and j in rs)or(o in(0,2)and j in ls and i in rs)):
            return False
    return len(reference)<len(program) and program[len(reference)][0]==4


def pair_labels(first,other):
    return Counter(greedy=int(sum(first)),alternative=int(sum(other)),
                   either=int(sum(g or a for g,a in zip(first,other,strict=True))),
                   branch_only=int(sum(a and not g for g,a in zip(first,other,strict=True))),
                   greedy_only=int(sum(g and not a for g,a in zip(first,other,strict=True))))
