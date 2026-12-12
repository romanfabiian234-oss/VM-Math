"""Opt-in exact typed elapsed-time domains; no text parser or implicit aliases.

An age A at p years before now implies age A+p-q at q years before
now. p and q range over integer intervals, optionally with an explicitly
asserted interval for their DIFFERENCE. This relation is supplied by the
caller, never inferred from a coincident pair of literal magnitudes.
"""
def _interval(v, *, nonnegative=False):
    if type(v)is not tuple or len(v)!=2 or any(type(x)is not int for x in v):raise ValueError('exact integer pair required')
    if v[0]>v[1] or nonnegative and v[0]<0:raise ValueError('invalid interval')
    return v

def analyze(age, p, q, *, difference=None, profile='age'):
    if type(age)is not int:raise ValueError('exact age integer required')
    if type(profile)is not str or profile not in ('age','signed'):raise ValueError('invalid profile')
    if profile=='age'and age<0:raise ValueError('negative reference age')
    p=_interval(p,nonnegative=True);q=_interval(q,nonnegative=True)
    lo,hi=p[0]-q[1],p[1]-q[0]
    if difference is not None:
        d=_interval(difference);lo=max(lo,d[0]);hi=min(hi,d[1])
    if profile=='age':lo=max(lo,-age)
    if lo>hi:return dict(status='infeasible',answers=None,witnesses=None)
    def witness(d):
        pp=max(p[0],q[0]+d);qq=pp-d
        assert p[0]<=pp<=p[1]and q[0]<=qq<=q[1]
        return (pp,qq)
    return dict(status='unique'if lo==hi else'uncertain',answers=(age+lo,age+hi),witnesses=(witness(lo),witness(hi)))
