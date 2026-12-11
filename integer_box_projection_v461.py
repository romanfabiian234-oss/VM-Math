"""Exact projection of a declared bounded two-integer domain with affine constraints."""
from fractions import Fraction as F
from integer_affine_goal_v451 import answer

def project(box,facts,goal):
    if len(box)!=2 or any(len(t)!=2 or any(type(z) is not int for z in t) for t in box):
        raise ValueError("finite integer rectangular domain required")
    (a,b),(c,d)=box
    if a>b or c>d or b-a>50000:raise ValueError("invalid or unsupported box")
    g,h,offset=map(F,goal)
    compiled=[(F(x),F(y),op,F(r)) for x,y,op,r in facts]
    count=0;smallest=largest=None;wl=wh=None
    for x in range(a,b+1):
        constraints=[(1,'>=',c),(1,'<=',d)]+[(v,op,r-u*x) for u,v,op,r in compiled]
        z=answer(constraints,(1,0),'exact')
        if z['state']=='inconsistent':continue
        lo,hi=z['bounds']
        assert lo is not None and hi is not None
        count+=hi-lo+1
        y1,y2=(lo,hi) if h>=0 else (hi,lo)
        v1,v2=g*x+h*y1+offset,g*x+h*y2+offset
        if smallest is None or v1<smallest:smallest=v1;wl=(x,y1)
        if largest is None or v2>largest:largest=v2;wh=(x,y2)
    status='inconsistent' if not count else 'certified' if smallest==largest else 'underdetermined'
    return dict(state=status,count=count,bounds=(smallest,largest),witnesses=(wl,wh))
