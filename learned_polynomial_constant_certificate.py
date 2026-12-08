"""Opt-in exact reuse of compiled, syntactically x-free subexpressions."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from learned_polynomial_pointer_trace import _graph, verify_trace


_KEYS=("node","op","left","right")


def _actions(actions):
    if not isinstance(actions,(list,tuple)):
        raise ValueError("malformed_constant_action_trace")
    out=[]
    for action in actions:
        if isinstance(action,dict) and all(k in action for k in _KEYS):
            out.append({k:action[k] for k in _KEYS})
        elif isinstance(action,(list,tuple)) and len(action)==4:
            out.append(dict(zip(_KEYS,action,strict=True)))
        else:
            raise ValueError("malformed_constant_action")
    return out


def _signature(nodes,actions):
    return tuple(nodes),tuple(tuple(a[k] for k in _KEYS) for a in actions)


@dataclass(frozen=True)
class _Receipts(Mapping):
    signature: tuple
    tape: Mapping

    def __getitem__(self,key):
        return self.tape[key]

    def __iter__(self):
        return iter(self.tape)

    def __len__(self):
        return len(self.tape)


def _freeze(a):
    return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)


def _same(a,b):
    return a[0]==b[0] and all(np.array_equal(x,y) for x,y in zip(a[1:],b[1:],strict=True))


def _scalar(z,arithmetic,zero):
    width=len(zero[1])
    if (not isinstance(z,(list,tuple)) or len(z)!=3
            or not isinstance(z[0],(int,bool,np.integer,np.bool_)) or z[0] not in (0,1)
            or any(not isinstance(x,np.ndarray) or x.shape!=(width,) or x.dtype.kind not in "biu"
                   or np.any((x!=0)&(x!=1)) for x in z[1:])):
        raise ValueError("invalid_constant_register")
    if not z[2].any():
        raise ValueError("invalid_constant_denominator")
    if arithmetic.absent(z) and not _same(z,zero):
        raise ValueError("noncanonical_constant_zero")
    return z


def constant_receipts(nodes,validated_actions,compiled_actions,arithmetic):
    """Return immutable exact scalar receipts for only syntactically x-free nodes.

    The input trace is already accepted through the learned ALU. Reconfirm
    selected provenance against the source graph, and require the compiled
    actions in that same order with explicit register coefficients.
    Cancellation cannot make a node eligible: syntactic dependency is
    propagated through both operands, even for zero multiplication.
    """
    nodes=_graph(nodes)
    actions=verify_trace(nodes,_actions(validated_actions))
    if not isinstance(compiled_actions,(tuple,list)) or len(actions)!=len(compiled_actions):
        raise ValueError("incomplete_constant_compile_trace")
    independent={i:v!=31 for i,(op,_,_,v) in enumerate(nodes) if op<0}
    scalars={i:arithmetic.literal(v) for i,(op,_,_,v) in enumerate(nodes) if op<0 and v!=31}
    receipts={}
    zero=arithmetic.zero
    for checked, compiled in zip(actions,compiled_actions,strict=True):
        if not isinstance(compiled,dict) or any(
                type(compiled.get(k)) is not int or compiled[k]!=checked[k] for k in _KEYS):
            raise ValueError("constant_compile_provenance")
        i,op,l,r=(checked[k] for k in _KEYS)
        independent[i]=independent[l] and independent[r]
        if not independent[i]:
            continue
        z=compiled.get("coefficients")
        if not isinstance(z,(tuple,list)) or len(z)!=3:
            raise ValueError("missing_constant_coefficient")
        z=tuple(_scalar(v,arithmetic,zero) for v in z)
        if not all(_same(v,zero) for v in z[1:]):
            raise ValueError("constant_has_nonzero_higher_coefficients")
        if op==3 and arithmetic.absent(scalars[r]):
            raise ValueError("constant_division_by_zero")
        reg=int(z[0][0]),_freeze(z[0][1]),_freeze(z[0][2])
        scalars[i]=receipts[i]=reg
    return _Receipts(_signature(nodes,actions),MappingProxyType(receipts))


def forward_with_constants(nodes,actions,candidate,literal,apply,constants,lift):
    """Replay a checked source in original action order, substituting receipts.

    lift converts a rational scalar receipt to the replay domain (identity
    in Q, or field.embed in Q(sqrt(D))). Return the final value and the
    number of internal learned operations actually skipped.
    """
    nodes=_graph(nodes)
    checked=verify_trace(nodes,_actions(actions))
    if (not isinstance(constants,Mapping) or (constants and (
            not isinstance(constants,_Receipts) or constants.signature!=_signature(nodes,checked)))):
        raise ValueError("constant_receipt_trace_mismatch")
    values={i:candidate if v==31 else literal(v)
            for i,(op,_,_,v) in enumerate(nodes) if op<0}
    skipped=0
    for event in checked:
        i,op,l,r=(event[k] for k in _KEYS)
        if i in constants:
            values[i]=lift(constants[i])
            skipped+=1
        else:
            values[i]=apply(op,values[l],values[r])
    return values[len(nodes)-1],skipped
