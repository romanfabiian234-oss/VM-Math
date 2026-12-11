"""Feasible integer counts under explicit nonoverlapping piecewise affine cost."""
from fractions import Fraction as F
from integer_affine_goal_v451 import answer

def feasible(costs,cap,strict=False):
    prior=None
    intervals=[]
    for low,high,slope,base in costs:
        if type(low) is not int or low<0 or (high is not None and (type(high) is not int or high<low)):
            raise ValueError('invalid piece bounds')
        if prior is not None and (prior[1] is None or low<=prior[1]):raise ValueError('overlap or unordered pieces')
        prior=low,high
        facts=[(1,'>=',low),(F(slope),'<' if strict else '<=',F(cap)-F(base))]
        if high is not None:facts.append((1,'<=',high))
        result=answer(facts,(1,0),'exact')
        if result['state']=='inconsistent':continue
        a,b=result['bounds']
        if intervals and intervals[-1][1]+1==a:intervals[-1]=(intervals[-1][0],b)
        else:intervals.append((a,b))
    return intervals
