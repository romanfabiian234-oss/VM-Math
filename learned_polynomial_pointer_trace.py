"""Separate frozen learned pointer choices from exact learned coefficient execution."""

import numpy as np
import torch

from train_polynomial_pointer_compiler import Arithmetic, MAX, features, ready


_KEYS=("node","op","left","right")


def _graph(nodes):
    if not isinstance(nodes,(tuple,list)) or not 1<=len(nodes)<=MAX:
        raise ValueError("graph_bound")
    clean=[]
    for i,row in enumerate(nodes):
        if not isinstance(row,(list,tuple)) or len(row)!=4 or any(type(x) is not int for x in row):
            raise ValueError("malformed_graph")
        op,l,r,v=row
        if op==-1:
            if l!=-1 or r!=-1 or not 0<=v<=31:
                raise ValueError("malformed_graph_leaf")
        elif not (0<=op<4 and 0<=l<i and 0<=r<i and v==0):
            raise ValueError("malformed_graph_edge")
        clean.append(tuple(row))
    return clean


def _leaves(nodes):
    return {i for i,(op,_,_,_) in enumerate(nodes) if op<0}


def _check(nodes,live,action):
    if not isinstance(action,dict) or not set(_KEYS)<=action.keys():
        raise ValueError("malformed_pointer_action")
    i,op,l,r=(action[k] for k in _KEYS)
    if (any(type(v) is not int for v in (i,op,l,r)) or not 0<=i<len(nodes)
            or i in live or l not in live or r not in live or (op,l,r)!=nodes[i][:3]):
        raise ValueError("pointer_or_opcode_mismatch")
    return {k:action[k] for k in _KEYS}


def verify_trace(nodes,actions):
    """Check a completed address trace independently, before numeric writes."""
    nodes=_graph(nodes)
    if not isinstance(actions,(list,tuple)) or len(actions)>len(nodes):
        raise ValueError("action_bound")
    live=_leaves(nodes)
    checked=[]
    for action in actions:
        z=_check(nodes,live,action)
        live.add(z["node"])
        checked.append(z)
    if len(live)!=len(nodes):
        raise ValueError("premature_stop")
    return tuple(checked)


@torch.inference_mode()
def select_trace(model,nodes,address_seed):
    """Use the trainer's learned scores and masks without numerical registers.

    Selected actions and STOP remain model choices; the host only refuses
    unsupported provenance. On valid arithmetic, decisions are the same as
    the trainer's original interleaved rollout with the same address seed.
    """
    nodes=_graph(nodes)
    meta,codes,live=features(nodes,np.random.default_rng(address_seed))
    meta,codes=(torch.from_numpy(x)[None] for x in (meta,codes))
    keys=model.key(codes)
    h=model.start[None]
    events=[]
    visible=_leaves(nodes)

    def out(status,reason=None,*,stop=False):
        return dict(status=status,reason=reason,actions=events,visited_nodes=len(visible),stop=stop)

    for _ in range(len(nodes)+1):
        can,remaining=ready(nodes,live)
        l=torch.from_numpy(live)[None]
        scores,h=model.stage(meta,torch.from_numpy(can)[None],l,h)
        selected=scores.argmax(1)
        i=int(selected[0])
        if i==MAX:
            if remaining:
                return out("refused","premature_stop",stop=True)
            verify_trace(nodes,events)
            return out("ok",stop=True)
        a,b,op=(int(z.argmax(1)[0]) for z in model.arguments(meta,keys,l,h,selected))
        action=dict(node=i,op=op,left=a,right=b)
        events.append(action)
        if not can[i]:
            return out("refused","pointer_or_opcode_mismatch")
        try:
            _check(nodes,visible,action)
        except ValueError as err:
            return out("refused",str(err))
        live[i]=True
        visible.add(i)
    return out("refused","action_bound")


class WidthArithmetic(Arithmetic):
    """The frozen learned coefficient ALU, with literals packed to 24 or 30 bits."""
    def __init__(self,backend,routes,width=24):
        if type(width) is not int or width not in (24,30):
            raise ValueError("expected coefficient width 24 or 30")
        self.width=width
        super().__init__(backend,routes)

    def literal(self,value):
        if type(value) is not int or not 0<=value<1<<self.width:
            raise ValueError("coefficient_literal_bound")
        n=np.fromiter((int(bit) for bit in f"{value:0{self.width}b}"),
                      dtype=np.uint8,count=self.width)
        d=np.zeros(self.width,dtype=np.uint8)
        d[-1]=1
        return 0,n,d


def replay_coefficients(nodes,actions,backend,routes,*,width=24):
    """Execute the complete validated trace; never return partial coefficients."""
    nodes=_graph(nodes)
    arithmetic=WidthArithmetic(backend,routes,width)
    values={i:((arithmetic.zero,arithmetic.one,arithmetic.zero) if v==31 else
               (arithmetic.literal(v),arithmetic.zero,arithmetic.zero))
            for i,(op,_,_,v) in enumerate(nodes) if op<0}
    events=[]

    def out(status,reason=None,*,coefficients=None,failure_action=None):
        logs=events if status=="ok" else [{k:a[k] for k in _KEYS} for a in events]
        return dict(status=status,reason=reason,coefficients=coefficients,actions=logs,
                    visited_nodes=len(values),alu_calls=arithmetic.calls,width=width,
                    failure_action=failure_action)

    try:
        checked=verify_trace(nodes,actions)
    except ValueError as err:
        return out("refused",str(err))
    for j,event in enumerate(checked):
        i,op,l,r=(event[k] for k in _KEYS)
        try:
            values[i]=arithmetic.apply(op,values[l],values[r])
        except ValueError as err:
            return out("refused",str(err),failure_action=j)
        events.append(dict(event,coefficients=values[i]))
    return out("ok",coefficients=values[len(nodes)-1])
