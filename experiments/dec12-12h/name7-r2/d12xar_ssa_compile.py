"""Check a deterministic Name7 policy and bound ideal soft-address errors.
All arithmetic below treats stored finite floats as exact rational parameters.
No claim about numerical rounding or the parser learning equality.
"""
from fractions import Fraction as Q
from math import isfinite
from d12xar_ssa_data import PAIRS,validate

def scalar(x):
    if type(x)is int:return Q(x)
    if type(x)is float and isfinite(x):return Q(x)
    raise ValueError('invalid coefficient')

def exp_bounds(x):
    if not 0<=x<=100:raise ValueError('certificate range')
    total=term=Q(1);n=128
    for i in range(1,n+1):term*=x/i;total+=term
    # Starting with term n+1, all ratios to successors are <= x/(n+2).
    return total,total+term*x/(n+1)/(1-x/(n+2))

def identify(scores,role_scores,strength,position,table,roles):
    if not len(scores)==len(role_scores)==len(table)==len(roles)==9 or len(position)!=3:raise ValueError('shape')
    lam=scalar(strength);bound=max(abs(scalar(v))for v in position)
    if lam<=bound:raise ValueError('address not certified')
    gaps=[];policy=[];payload=[]
    def gap(row,t,k):
        if len(row)!=k or type(t)is not int or not 0<=t<k:raise ValueError('invalid target')
        z=list(map(scalar,row));g=z[t]-max(z[:t]+z[t+1:])
        if g<=0:raise ValueError('invalid learned mode')
        return g
    for a in range(9):
        policy.append(gap(role_scores[a],roles[a],3))
        block=table[a]
        if len(block)!=7 or any(len(q)!=7 for q in block)or len(scores[a])!=49:raise ValueError('primitive shape')
        for j,row in enumerate(scores[a]):
            u=block[j//7][j%7]
            gaps.append(gap(row,u,7));payload.append(u)
    payload.extend(roles)
    return bytes(payload),dict(table=6/exp_bounds(min(gaps))[0],policy=2/exp_bounds(min(policy))[0],
        lookup=1/exp_bounds(lam-bound)[0],inflation=exp_bounds(lam+bound)[1])

def execute(payload,word,certificate=None):
    if type(payload)is not bytes or len(payload)!=450 or max(payload[:441])>=7 or max(payload[441:])>=3:
        raise ValueError('invalid payload')
    init,steps=validate(word);mem=dict(init)
    # Integer counters count duplicated uses if a subexpression is reused.
    uses={k:0 for k in mem};weight=uses.copy()
    for dest,k,q in steps:
        a=k-7;left,right=(q[j]for j in PAIRS[payload[441+a]])
        uses[dest]=1+uses[left]+uses[right]
        weight[dest]=2*(len(mem)-1)+weight[left]+weight[right]
        mem[dest]=payload[49*a+7*mem[left]+mem[right]]
    if certificate is None:return mem[dest]
    e=uses[dest]*(certificate['table']+certificate['policy'])+weight[dest]*certificate['lookup']
    return mem[dest],e

def dilution(payload,bounds):
    """Construct a legal finite-width counterexample symbolically, not by
    materializing a giant tensor. Only one initial register differs from b.
    """
    if bounds['table']>=Q(1,2):raise ValueError('no dominance bound')
    w=max(3,2+int(2*bounds['inflation']/(Q(1,2)-bounds['table'])))
    if w>2**31-2:raise ValueError('would exceed name domain')
    assert 2*bounds['inflation']/(w-1)+bounds['table']<Q(1,2)
    for a in range(9):
        for b in range(7):
            for x in range(7):
                expected=payload[49*a+7*x+b];other=payload[49*a+8*b]
                if expected!=other:
                    return dict(width=w,op=a+7,exceptional_role=PAIRS[payload[441+a]][0],
                                exceptional_value=x,other_value=b,hard=expected,soft=other)
    raise ValueError('insensitive family')
