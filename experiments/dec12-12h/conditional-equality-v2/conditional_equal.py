"""Opt-in EXACT evaluation under one EXPLICIT equality of 3 physical slots.

Never infer the equality from coincident literal values. The caller supplies
and is responsible for a language-justified predicate. This module does not
parse language, train models, change VM-Math defaults, or implement rounding.
The existing proven repeated-input catalogue supplies the exact quotient.
"""
import d12s_integer_plan_extended as E
import d12xa_virtual_classes as V

def _plan(plan):
    E.validate(plan)
    if set(plan[:3])!={0,1,2}:raise ValueError('exactly physical slots 0,1,2 required')
    return tuple(plan)

def _equality(equal_slots):
    if type(equal_slots)not in(tuple,list)or len(equal_slots)!=2 or any(type(i)is not int for i in equal_slots):raise ValueError('explicit pair of integer slot indices required')
    if len(set(equal_slots))!=2 or not set(equal_slots)<={0,1,2}:raise ValueError('two distinct physical slots required')
    return tuple(sorted(equal_slots))

def lift(plan,equal_slots):
    """Substitute the declared equal pair into two independent variables.

    The equal value is new input0, the remaining physical value input1;
    the second occurrence of input0 becomes formal alias slot2, family0.
    Every operation/order/zero-divisor check is unchanged by substitution.
    """
    p=_plan(plan);pair=_equality(equal_slots);seen=False;roles=[]
    for i in p[:3]:
        if i not in pair:roles.append(1)
        elif seen:roles.append(2)
        else:roles.append(0);seen=True
    return 0,tuple(roles)+p[3:]

def key(plan,equal_slots):
    """Equality key ONLY within the independently supplied predicate."""
    pair=_equality(equal_slots)
    return ('physical3-declared-equality-v1',pair,V.key(*lift(plan,pair)))

def equivalent(first,second,equal_slots=None):
    a,b=_plan(first),_plan(second)
    if equal_slots is None:return E.key(a)==E.key(b)
    return key(a,equal_slots)==key(b,equal_slots)

def evaluate(plan,values):
    p=_plan(plan)
    if type(values)not in(tuple,list)or len(values)!=3 or any(type(x)is not int for x in values):raise ValueError('three signed integer inputs required')
    i,j,k,u,v=p
    def op(a,t,b):
        if t==0:return a+b
        if t==1:return a-b
        if t==2:return a*b
        return a//b if b and a%b==0 else None
    mid=op(values[i],u,values[j])
    if mid is None:return None
    return op(mid,v,values[k])if v<4 else op(values[k],1 if v==4 else 3,mid)

def accepts(prediction,gold,values,equal_slots=None):
    """Full-function acceptance, with defined gold and consistent predicate.

    None prediction is abstention. Invalid gold/inputs/predicate raise rather
    than being counted as a solved task. Matching numerical answers alone
    NEVER suffices; even equal None outputs are not successful answers.
    """
    p=_plan(gold);truth=evaluate(p,values)
    if equal_slots is not None:
        pair=_equality(equal_slots)
        if values[pair[0]]!=values[pair[1]]:raise ValueError('declared equality contradicts supplied values')
    if truth is None:raise ValueError('gold undefined at supplied inputs')
    if prediction is None:return False
    actual=evaluate(prediction,values)
    if actual is None:return False
    same=equivalent(prediction,p,equal_slots)
    if same and actual!=truth:raise ArithmeticError('catalogue/substitution inconsistency')
    return same
