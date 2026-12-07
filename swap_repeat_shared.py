"""Power repeated blocks without redrawing a declared persistent flag."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product

from affine_slice import rational
from swap_flag_prob import Flag
from swap_probability import Distribution
from swap_repeat import repeats


def shared_repeats(size,block,query,loops,priors,*,model_cap=64,bit_cap=8192):
    seq=tuple(block)
    if type(model_cap) is not int or model_cap<1 or len(priors)>128:
        raise ValueError('positive bounded model cap required')
    if any(isinstance(z,Flag) and type(z.positive) is not bool for _,_,z in seq):
        raise ValueError('invalid flag polarity')
    names=sorted({z.name for _,_,z in seq if isinstance(z,Flag)})
    if any(k not in priors for k in names):
        raise ValueError('missing fixed prior')
    p={k:rational(priors[k]) for k in names}
    if any(not 0<=v<=1 for v in p.values()):
        raise ValueError('invalid prior')
    reduced=tuple((False,True) if 0<p[k]<1 else (p[k]==1,) for k in names)
    if 2**sum(len(x)==2 for x in reduced)>model_cap:
        return Distribution('unresolved',{},0,0)
    totals=defaultdict(Q)
    count,peak=0,0
    for choice in product(*reduced):
        world=dict(zip(names,choice))
        w=Q(1)
        for key,bit in world.items():
            w*=p[key] if bit else 1-p[key]
        block=tuple((a,b,Q(world[z.name]==z.positive) if isinstance(z,Flag) else z)
                    for a,b,z in seq)
        mat=repeats(size,block,query,loops,bit_cap=bit_cap)
        count+=mat.transitions
        peak=max(peak,mat.peak)
        if mat.status!='exact':
            return Distribution('unresolved',{},peak,count)
        for k,num in mat.masses.items():
            totals[k]+=w*num
            if totals[k].denominator.bit_length()>bit_cap:
                return Distribution('unresolved',{},peak,count)
    return Distribution('exact',dict(totals),peak,count)
