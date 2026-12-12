"""Opt-in quality check for labeled training traces, NOT a model at inference.
If a written multiplier and a repeated visible operand have the same value,
agreement at that value cannot distinguish different mathematical functions.
The alert only requests semantic review. Never overwrite a label on a cue.
Input: lowercase token sequence with exactly two '<n>' placeholders, two
unsigned integers in text order, index 0 or 1 of the copied slot, one lifted
program using slots 0,1,2 exactly once (slot 2 aliases the copied slot).
"""
import d12xa_virtual_classes as C
MULT={2:{'twice','twicefold','double','doubled','half','halves','pair','pairs'},
      3:{'triple','tripled','thrice','third','thirds'},
      4:{'quadruple','quarter','quarters','fourth','fourths'},
      7:{'week','weeks'},12:{'dozen','dozens','year','years'},60:{'minute','minutes','hour','hours'}}
def review(tokens,values,alias,plan):
    if type(tokens)not in (tuple,list)or not all(type(t)is str for t in tokens)or tokens.count('<n>')!=2:
        raise ValueError('expected two-slot masked token sequence')
    if type(values)not in (tuple,list)or len(values)!=2 or any(type(x)is not int or not 0<=x<=999999 for x in values):
        raise ValueError('expected two nonnegative physical integers')
    if type(alias)is not int or alias not in (0,1):raise ValueError('expected physical alias index')
    original=C.key(alias,plan);answer=C.evaluate(alias,plan,*values)
    if answer is None:raise ValueError('expected defined original arithmetic')
    h=values[alias]
    clean={'status':'no_specific_warning','alternatives':[]}
    if h not in MULT or not MULT[h].intersection(tokens):return clean
    swap=tuple(2 if i==alias else alias if i==2 else i for i in plan[:3])+tuple(plan[3:])
    if C.key(alias,swap)!=original:raise ArithmeticError('copy lift invariant violated')
    proposals={}
    for p in (tuple(plan),swap):
        op=p[4] if p[2]==2 else p[3]
        if op not in (2,3,5):continue
        candidate=C.key(h,p)
        if candidate==original:continue
        if C.evaluate(h,p,*values)!=answer:raise ArithmeticError('collision value mismatch')
        proposals.setdefault(candidate,dict(family=h,plan=p))
    if not proposals:return clean
    return {'status':'requires_semantic_review','alternatives':list(proposals.values())}
def self_test():
    # Author-created contrasts. At coinciding input 2 the expressions agree.
    t=('start','<n>','add','<n>','then','double')
    p=(0,1,2,0,2)
    r=review(t,(2,8),0,p)
    assert r['status']=='requires_semantic_review'
    assert C.evaluate(0,p,2,8)==C.evaluate(2,p,2,8)==20
    assert C.evaluate(0,p,3,8)==33 and C.evaluate(2,p,3,8)==22
    assert not review(t,(3,8),0,p)['alternatives']
    assert not review(t[:-1],(2,8),0,p)['alternatives']
    assert not review(t,(2,8),0,(0,1,2,0,0))['alternatives']
    # Even this warning may be spurious: double can describe a room type.
    w=('double','room','<n>','nights','<n>','dollars','each')
    assert review(w,(2,8),0,p)['status']=='requires_semantic_review'
    return 7
if __name__=='__main__':print(self_test())
