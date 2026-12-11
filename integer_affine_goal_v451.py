"""Exact certification for one integer degree of freedom and affine goals.

Facts: (rational coefficient of x, relation, rational RHS).
Goal: (rational coefficient of x, constant) with mode exact/min/max.
The text application must supply the facts and choose the goal mode; this
module never guesses them or merges an optimum with exact identifiability.
"""
from fractions import Fraction as F
from math import floor,ceil

def answer(facts, goal, mode):
    if mode not in ('exact','min','max'):raise ValueError("unsupported goal")
    a,b=map(F,goal)
    lo=hi=None
    lower=lambda l,p:p if l is None else max(l,p)
    upper=lambda h,p:p if h is None else min(h,p)
    for coefficient,relation,rhs in facts:
        coefficient,rhs=F(coefficient),F(rhs)
        if relation not in ('<','<=','>','>=','='):raise ValueError("unsupported relation")
        if not coefficient:
            good={'<':0<rhs,'<=':0<=rhs,'>':0>rhs,'>=':0>=rhs,'=':0==rhs}[relation]
            if not good:return dict(state='inconsistent',bounds=None)
            continue
        if coefficient<0:
            relation={'<':'>','>':'<','<=':'>=','>=':'<=','=':'='}[relation]
        endpoint=rhs/coefficient
        if relation=='=':
            lo=lower(lo,ceil(endpoint));hi=upper(hi,floor(endpoint))
        elif relation=='<':hi=upper(hi,ceil(endpoint)-1)
        elif relation=='<=':hi=upper(hi,floor(endpoint))
        elif relation=='>':lo=lower(lo,floor(endpoint)+1)
        elif relation=='>=':lo=lower(lo,ceil(endpoint))
    if lo is not None and hi is not None and lo>hi:return dict(state='inconsistent',bounds=None)
    bounds=(lo,hi)
    x=lo if lo is not None else hi if hi is not None else 0
    if not a or (lo is not None and lo==hi):
        return dict(state='certified',bounds=bounds,value=a*x+b,witness=x)
    if mode=='exact':
        y=x+1 if hi is None or x<hi else x-1
        return dict(state='underdetermined',bounds=bounds,witnesses=((x,a*x+b),(y,a*y+b)))
    low_is_optimal=(a>0)==(mode=='min')
    optimum=lo if low_is_optimal else hi
    if optimum is None:return dict(state='unbounded',bounds=bounds,witness=x,ray=-1 if low_is_optimal else 1)
    return dict(state='certified',bounds=bounds,value=a*optimum+b,witness=optimum)
