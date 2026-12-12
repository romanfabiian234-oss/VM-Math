"""Opt-in point-value guard under a CALLER-SUPPLIED and verified ratio intent.

This is not a semantic parser, model improvement, or full-function equality
checker. The caller already supplies n/d, intent, and units/domain validity.
A numeric acceptance proves only that this candidate value matches that
provided arithmetic contract on this input. Never rerank other plans here.
"""
from dataclasses import dataclass
from fractions import Fraction
from d12xsr_quantity_intent import ratio,Intent

@dataclass(frozen=True)
class Validation:
    status:str
    value:object
    reason:str
    semantic_equivalence_proven:bool=False

def guard(n,d,intent,candidate):
    expected=ratio(n,d,intent)
    if expected.status!='answer':return Validation(expected.status,None,expected.reason)
    if candidate is None:return Validation('abstain',None,'candidate abstained')
    if type(candidate)not in(int,Fraction):return Validation('abstain',None,'exact integer or Fraction candidate required')
    if candidate!=expected.value:return Validation('abstain',None,'candidate violates caller-supplied ratio value')
    return Validation('point_value_validated',candidate,'matches caller-supplied typed ratio; not a language interpretation proof')
