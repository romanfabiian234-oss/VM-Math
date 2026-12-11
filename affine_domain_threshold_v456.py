"""Exact count/grid/continuous affine constraints with endpoint attainment flags."""
from fractions import Fraction as F
from integer_affine_goal_v451 import answer

def interval(facts):
    lo=hi=None
    def merge(endpoint,v,closed,lower):
        if endpoint is None:return v,closed
        a,b=endpoint
        if v==a:return a,b and closed
        return (v,closed) if (v>a if lower else v<a) else endpoint
    for a,r,b in facts:
        a,b=F(a),F(b)
        if r not in ('<','<=','>','>=','='):raise ValueError('invalid relation')
        if a==0:
            if not {'<':0<b,'<=':0<=b,'>':0>b,'>=':0>=b,'=':0==b}[r]:return None
            continue
        v=b/a
        if a<0:r={'<':'>','>':'<','<=':'>=','>=':'<=','=':'='}[r]
        if r in ('>','>=','='):lo=merge(lo,v,r!='>',True)
        if r in ('<','<=','='):hi=merge(hi,v,r!='<',False)
    if lo is not None and hi is not None and (lo[0]>hi[0] or lo[0]==hi[0] and not (lo[1] and hi[1])):
        return None
    return lo,hi

def extremum(facts,mode,quantum=None):
    if mode not in ('min','max'):raise ValueError('invalid goal')
    facts=tuple(facts)
    if quantum is not None:
        q=F(quantum)
        if q<=0:raise ValueError('positive quantum required')
        got=answer([(F(a)*q,r,F(b)) for a,r,b in facts],(q,0),mode)
        return got['state'],got.get('value')
    fb=interval(facts)
    if fb is None:return 'inconsistent',None
    edge=fb[0 if mode=='min' else 1]
    if edge is None:return 'unbounded',None
    return ('certified' if edge[1] else 'finite_not_attained'),edge[0]
