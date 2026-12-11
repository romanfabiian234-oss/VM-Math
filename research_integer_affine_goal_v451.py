"""Check exact interval projection / optimization with independent enumeration."""
import argparse,collections,json,operator,random
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from integer_affine_goal_v451 import answer
OPS={'<':operator.lt,'>':operator.gt,'<=':operator.le,'>=':operator.ge,'=':operator.eq}
def check(facts,obj,mode):
    oracle=[(x,obj[0]*x+obj[1]) for x in range(-37,38)
        if all(OPS[r](a*x,b) for a,r,b in facts)]
    got=answer(facts,obj,mode)
    if not oracle:assert got['state']=='inconsistent', (facts,obj,mode,got)
    else:
        if len(oracle)==1 or obj[0]==0 or mode in ('min','max'):
            expected=(min if mode!='max' else max)(v for _,v in oracle)
            assert got['state']=='certified' and got['value']==expected and (got['witness'],expected) in oracle
        else:
            assert got['state']=='underdetermined'
            assert all(pair in oracle for pair in got['witnesses'])
            assert got['witnesses'][0][1]!=got['witnesses'][1][1]
    return got['state']
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    r=random.Random(45103);stats=collections.Counter()
    for _ in range(500):
        E=[(1,'>=',-36),(1,'<=',36)]+[(F(r.randint(-9,9),r.randint(1,4)),r.choice(list(OPS)),F(r.randint(-50,50),r.randint(1,5))) for _ in range(r.randint(0,5))]
        obj=F(r.randint(-10,10),r.randrange(1,6)),F(r.randint(-99,99),r.randrange(1,6))
        for k in ('exact','min','max'):stats[check(E,obj,k)]+=1
    for f,goal,mode,expected in [
        ([(1,'>',8)],(1,-2),'exact','underdetermined'),
        ([(1,'=',8)],(1,-2),'exact','certified'),
        ([(1,'>=',8)],(200,-600),'min','certified'),
        ([(1,'<=',80)],(1,0),'max','certified'),
        ([(1,'>',8)],(1,-2),'max','unbounded'),
        ([(1,'<',8)],(1,-2),'min','unbounded'),
        ([(1,'<',8)],(-1,2),'max','unbounded'),
        ([(0,'<',0)],(1,0),'exact','inconsistent'),
        ([(2,'=',3)],(1,0),'exact','inconsistent'),
        ([(1,'>',8)],(0,3),'exact','certified'),
        ([],(-1,3),'min','unbounded'),
        ([],(1,3),'max','unbounded')]:
        g=answer(f,goal,mode);assert g['state']==expected
        if g['state']=='unbounded':
            x=g['witness'];d=g['ray']
            assert all(OPS[op](c*(x+n*d),y) for n in (0,1,1000) for c,op,y in f)
            assert (goal[0]*d>0)==(mode=='max')
        stats['independent_open_case']+=1
    atomic(a.out,dict(route='integer_affine_goal_certified',counts=dict(stats),bounded_checks=1500,
          limitation='One integer variable after correctly grounded relations; no nonlinear, divisibility, unit inference or language-to-constraint claims.'))
if __name__=='__main__':main()
