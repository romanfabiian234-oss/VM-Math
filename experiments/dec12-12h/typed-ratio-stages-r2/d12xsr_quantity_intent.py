"""Typed ratio arithmetic only; never an automatic natural-language router.

The caller must independently establish the expression, units, intent, and
physical preconditions. Numerical divisibility does not establish intent.
No VM-Math default, pretrained model, parser, or held evaluation is changed.
"""
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

class Intent(Enum):
    EXACT='exact_integer_ratio'
    MAX_WHOLE='maximum_whole_count'
    REQUIRED_WHOLE='whole_units_required_to_cover'
    CONTINUOUS='continuous_rational_quantity'
    UNKNOWN='unresolved_intent'

@dataclass(frozen=True)
class Decision:
    intent:Intent
    status:str
    value:object
    reason:str

def ratio(n,d,intent):
    if type(n)is not int or type(d)is not int:raise ValueError('signed integer ratio inputs required')
    if type(intent)is not Intent:raise ValueError('explicit typed intent required')
    if d==0:return Decision(intent,'invalid_domain',None,'zero divisor')
    if intent is Intent.UNKNOWN:return Decision(intent,'abstain',None,'intent not independently established')
    if intent is Intent.EXACT:
        if n%d:return Decision(intent,'abstain',None,'outside declared exact-integer division contract')
        return Decision(intent,'answer',n//d,'verified exact integer ratio')
    if intent is Intent.CONTINUOUS:return Decision(intent,'answer',Fraction(n,d),'exact rational, no rounding')
    if n<0 or d<0:return Decision(intent,'invalid_domain',None,'whole-count contract requires n>=0 and d>0')
    if intent is Intent.MAX_WHOLE:return Decision(intent,'answer',n//d,'verified capacity intent: floor')
    if intent is Intent.REQUIRED_WHOLE:return Decision(intent,'answer',(n+d-1)//d,'verified coverage intent: ceiling')
    raise AssertionError('unhandled intent')
