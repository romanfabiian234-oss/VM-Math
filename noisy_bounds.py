"""Tight posterior-mean bounds across mixtures of admissible error mechanisms."""
from dataclasses import dataclass
from fractions import Fraction as Q

from noisy_probability import inferred,posterior,prepare,validate_likelihood


@dataclass(frozen=True)
class EvidenceBounds:
    status:str
    min_probability:Q | None
    max_probability:Q | None
    min_mean:Q | None
    max_mean:Q | None
    usable_models:int


def bound_means(events, likelihoods, *, base=0, limit=4096):
    """The supplied likelihood laws are jointly exhaustive by external contract.

    The unknown true law may be any mixture with fixed prior mixture weights.
    If observation has positive evidence, its conditional mean is a convex
    combination of per-model means weighted by model evidence. No zero-evidence
    law is assigned an artificial mean. Variance does not get this guarantee.
    """
    worlds=tuple(validate_likelihood(x) for x in likelihoods)
    if not 1<=len(worlds)<=64:
        raise ValueError('nonempty bounded list of candidate measurement laws required')
    common=tuple(events)
    prior=prepare(common,set().union(*(k.keys() for k in worlds)),base=base,limit=limit)
    if prior.status=='unresolved':
        # Different laws can each fit below the cap when their union does not.
        results=tuple(inferred(common,x,base=base,limit=limit) for x in worlds)
    else:
        results=tuple(posterior(prior,x) for x in worlds)
    if any(x.status=='unresolved' for x in results):
        return EvidenceBounds('unresolved',None,None,None,None,0)
    values=[x.mean for x in results if x.status=='exact']
    a=min(x.evidence for x in results)
    b=max(x.evidence for x in results)
    if not values:
        return EvidenceBounds('impossible',a,b,None,None,0)
    lo,hi=min(values),max(values)
    return EvidenceBounds('proved' if lo==hi else 'range',a,b,lo,hi,len(values))
