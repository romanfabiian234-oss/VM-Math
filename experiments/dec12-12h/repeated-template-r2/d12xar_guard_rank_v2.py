"""Opt-in compiled first-winner plus near-tie guard for repeated templates.

No global prompt or score cache. A caller must use the SAME frozen
model, numerical profile and tokenizer (one opaque epoch token), and
certify magnitude-independent singleton logits. Different masked text,
type/scope mismatch or stale epoch is NOT a cache hit. Compile once per
template and discard on model change. Never evaluate untrusted bytecode.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
import d12xar_least as L
K=L.K
EPS=1.e-5  # inherited empirical margin policy, NOT a universal error bound
TOTAL=tuple(d==K.T for d in K.DOM)
EVERY=(1<<31)-1

@lru_cache(1)
def coverage():
    return tuple(sum(1<<k for k,c in enumerate(L.closures())if d in c)for d in K.DOM)

def positions(z,kind):
    """Yield original path indices that must be retained, in priority order."""
    if kind not in ('prefix','least'):raise ValueError('strategy')
    if type(z)not in (list,tuple)or len(z)!=144 or any(type(v)is not float or not isfinite(v)for v in z):
        raise ValueError('144 finite binary64 scores')
    order=sorted(range(144),key=z.__getitem__,reverse=True)
    bits=coverage() if kind=='least'else None
    once=twice=0;last_eligible=None
    for j in order:
        # If every world already has a legal candidate, a sufficiently
        # low suffix cannot be first or within EPS of the first.
        if twice==EVERY or (once==EVERY and last_eligible-z[j]>EPS):break
        if bits is None:
            # Prefix comparator uses no nontrivial implication reasoning.
            yield j
            if TOTAL[j]:
                twice=once;once=EVERY;last_eligible=z[j]
            continue
        mask=bits[j]
        if mask & ~once:
            last_eligible=z[j]
            yield j
        elif mask & ~twice and last_eligible is not None and last_eligible-z[j]<=EPS:
            yield j
        twice|=mask&once;once|=mask

def compile_order(z,kind='least'):
    # A byte per path id and a byte per inclusive threat-window end.
    # Every retained path uses the SAME binary64 subtraction as the guard.
    keep=list(positions(z,kind));end=0;out=bytearray()
    for i,p in enumerate(keep):
        end=max(end,i)
        while end+1<len(keep)and z[p]-z[keep[end+1]]<=EPS:end+=1
        out.extend((p,end))
    return bytes(out)

def in_scope(x):
    return type(x)in (list,tuple)and len(x)==3 and all(type(v)is int and 1<=v<=999999 for v in x)and len(set(x))==3

def _run(x,code,reference):
    for i in range(0,len(code),2):
        j=code[i]
        y=K.exact(K.PLANS[j],x)
        if y is None:continue
        for h in range(i+2,2*code[i+1]+1,2):
            if K.exact(K.PLANS[code[h]],x)is not None:return reference(),True
        return (K.PLANS[j],y),False
    raise ArithmeticError('bad compiled order')

def guard(x,code,reference):
    if not in_scope(x):raise ValueError('three pairwise-distinct positive 1..999999 integers')
    return _run(x,code,reference)

@dataclass(frozen=True,slots=True,repr=False)
class Bound:
    epoch:object
    tokens:tuple
    code:bytes
    def replay(self,epoch,tokens,x,reference):
        if epoch is not self.epoch:raise ValueError('different scorer epoch')
        if type(tokens)is not tuple or len(tokens)!=len(self.tokens)or any(type(w)is not str for w in tokens):
            raise ValueError('require exact tuple of exact strings')
        if self.tokens!=tokens:raise ValueError('different masked tokens')
        return guard(x,self.code,reference)
    def __reduce__(self):
        raise TypeError('memory-only diagnostic')

def bind(epoch,tokens,z,*,magnitude_free,kind='least'):
    if type(epoch)is not object or magnitude_free is not True:
        raise ValueError('need opaque epoch and confirmed fixed singleton score semantics')
    if type(tokens)is not tuple or tokens.count('<n>')!=3 or len(tokens)>150 or any(type(w)is not str or not w or len(w)>256 or any(c.isdigit()for c in w)for w in tokens):
        raise ValueError('expected frozen masked triple tokens')
    return Bound(epoch,tokens,compile_order(z,kind))
