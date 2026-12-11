"""Exact inverse sets for a capped charge per started positive block."""
import argparse
from fractions import Fraction as F
from math import ceil
from pathlib import Path
from random import Random
from experiment_queue import atomic
from integer_affine_goal_v451 import answer

def inverse(step,rate,cap,charge,*,upper=None,grid=None):
    step,rate,cap,charge=map(F,(step,rate,cap,charge))
    upper=None if upper is None else F(upper)
    if min(step,rate,cap)<=0 or upper is not None and upper<0:raise ValueError("unsupported domain")
    if charge<0 or charge>cap:return None
    if charge==0:a,b,closed=F(0),F(0),True
    elif charge==cap:a,b,closed=(ceil(cap/rate)-1)*step,None,False
    else:
        k=charge/rate
        if k.denominator!=1:return None
        a,b,closed=(k-1)*step,k*step,False
    if upper is not None:b=upper if b is None else min(b,upper)
    if b is not None and (a>b or a==b and not closed):return None
    if grid is not None:
        q=F(grid)
        if q<=0:raise ValueError("positive time grid required")
        f=[(q,'>=' if closed else '>',a)]
        if b is not None:f.append((q,'<=',b))
        result=answer(f,(1,0),'exact')
        if result['state']=='inconsistent':return None
        lo,hi=result['bounds']
        return q*lo,None if hi is None else q*hi,True
    return a,b,closed

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    def fee(t,k,r,cap):return min(F(cap),F(r)*ceil(F(t)/F(k)))
    assert [fee(i,30,'0.5',10) for i in (0,15,20,35,75,125)]==list(map(F,[0,'.5','.5','1','1.5','2.5']))
    assert inverse(30,'.5',10,'2.5')==(120,150,False)
    assert inverse(30,'.5',10,10)==(570,None,False)
    assert inverse(30,'.5',10,10,upper=480) is None
    assert inverse(30,'.5',10,'.75') is None
    assert inverse(30,'.5',10,'2.5',grid=1)==(121,150,True)
    assert inverse(30,'.5',10,10,upper=600,grid=1)==(571,600,True)
    rr=Random(4581);checks=0
    for _ in range(800):
        k=F(rr.randint(1,30),rr.randint(1,4));r=F(rr.randint(1,20),rr.randint(1,3))
        g=F(rr.randint(1,9),rr.randint(1,7));upper=g*rr.randint(1,108);cap=F(rr.randint(1,70),rr.randint(1,3))
        y=rr.choice([fee(upper,k,r,cap),cap,0,fee(upper/2,k,r,cap),F(rr.randint(1,200),7)])
        got=inverse(k,r,cap,y,upper=upper,grid=g)
        actual=[g*n for n in range(int(upper/g)+1) if fee(g*n,k,r,cap)==y]
        assert got==(None if not actual else (min(actual),max(actual),True))
        checks+=1
    atomic(a.out,dict(route='capped_started_block_inverse',checks=checks,
        cases=dict(fee_2_50_continuous_interval='(120,150]',fee_2_50_integer_minutes='121–150',
            capped_10_continuous_interval='(570,+infinity)',invoice_0_75_inconsistent=True,
            capped_10_impossible_in_0_to_480=True),
        source='https://tasks.illustrativemathematics.org/content-standards/tasks/588',
        limitation='One publisher problem, exact check after rate/block/cap domain supplied. No tariff guidance or learned inference.'))
if __name__=='__main__':main()
