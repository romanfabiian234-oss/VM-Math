"""Verifiable coverage receipt for a finite integer two-variable projection."""
from fractions import Fraction as F
from math import ceil,floor
from operator import eq,lt,le,gt,ge

OPS={'=':eq,'<':lt,'<=':le,'>':gt,'>=':ge}
FLIP={'=':'=','<':'>','>':'<','<=':'>=','>=':'<='}
def fiber_constraints(x,box_y,facts):
    c,d=box_y
    return [(F(1),'>=',F(c)),(F(1),'<=',F(d))]+[(F(b),r,F(k)-F(a)*x) for a,b,r,k in facts]
def domain(atom):
    a,r,b=atom
    if r not in OPS:raise ValueError('unsupported relation')
    if a==0:return (None,None) if OPS[r](0,b) else (1,0)
    p=b/a
    if a<0:r=FLIP[r]
    if r=='=':return ceil(p),floor(p)
    if r=='<':return None,ceil(p)-1
    if r=='<=':return None,floor(p)
    if r=='>':return floor(p)+1,None
    if r=='>=':return ceil(p),None
    raise ValueError('bad relation')
def certify(box,facts):
    if len(box)!=2 or any(len(r)!=2 or any(type(z) is not int for z in r) or r[0]>r[1] for r in box):
        raise ValueError('invalid finite box')
    if box[0][1]-box[0][0]>50000:raise ValueError('finite outer budget exceeded')
    rows=[]
    for x in range(box[0][0],box[0][1]+1):
        atoms=fiber_constraints(x,box[1],facts)
        span=[domain(a) for a in atoms]
        li=max((i for i,v in enumerate(span) if v[0] is not None),key=lambda i:span[i][0])
        ri=min((i for i,v in enumerate(span) if v[1] is not None),key=lambda i:span[i][1])
        y1,y2=span[li][0],span[ri][1]
        rows.append((x,y1,y2,li,ri))
    return rows
def check_bound(row,atom,lower):
    # Verify exclusion of an entire forbidden half-line from its closest point,
    # independently of the floor/ceil implementation in certify().
    a,r,b=atom
    y=row-1 if lower else row+1
    if not a:return not OPS[r](0,b)
    if r=='=':return not OPS['>='](a*y,b) if (lower==(a>0)) else not OPS['<='](a*y,b)
    # Constant contradiction proves any half-line empty.
    good=OPS[r](a*y,b)
    if not a:return not good
    if lower==(a>0):return r in ('>','>=') and not good
    return r in ('<','<=') and not good

def verify(box,facts,goal,receipt):
    if len(box)!=2 or any(len(r)!=2 or any(type(z) is not int for z in r) or r[0]>r[1] for r in box):
        return None
    a,b=box[0]
    if len(receipt)!=b-a+1:return None
    k,m,c=map(F,goal); total=0;minval=maxval=None;low_w=high_w=None
    for x,z in zip(range(a,b+1),receipt,strict=True):
        if not isinstance(z,(tuple,list)) or len(z)!=5 or any(type(j) is not int for j in z):return None
        xx,lo,hi,L,R=z
        facts_at=fiber_constraints(x,box[1],facts)
        if x!=xx or not (0<=L<len(facts_at) and 0<=R<len(facts_at)):return None
        if not check_bound(lo,facts_at[L],True) or not check_bound(hi,facts_at[R],False):return None
        if lo>hi:continue
        if not all(OPS[op](v*y,r) for y in (lo,hi) for v,op,r in facts_at):return None
        total+=hi-lo+1
        xlow,xhigh=(lo,hi) if m>=0 else (hi,lo)
        vl,vh=k*x+m*xlow+c,k*x+m*xhigh+c
        if minval is None or vl<minval:minval=vl;low_w=(x,xlow)
        if maxval is None or vh>maxval:maxval=vh;high_w=(x,xhigh)
    state='inconsistent' if not total else 'certified' if minval==maxval else 'underdetermined'
    return dict(state=state,count=total,bounds=(minval,maxval),witnesses=(low_w,high_w))
