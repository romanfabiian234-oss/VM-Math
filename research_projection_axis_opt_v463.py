"""Compare exact receipt size and actual CPU timing under swapped slices."""
import argparse,collections,random,statistics,time,json
from fractions import Fraction as F
from pathlib import Path
from projection_axis_opt_v463 import make_receipt,check_receipt
from bounded_projection_receipt_v462 import certify,verify,OPS
from experiment_queue import atomic
def same(a,b):return all(a[k]==b[k] for k in ('state','count','bounds'))
def check_witness(z,E,goal):
    a,b,c=map(F,goal)
    for p,w in zip(z['witnesses'],z['bounds']):
        if p is None:assert w is None;continue
        i,j=p
        assert a*i+b*j+c==w and all(OPS[op](F(q)*i+F(r)*j,F(k)) for q,r,op,k in E)
def exercise(box,E,o,repeats):
    times=[[],[]]; sizes=[[],[]];ns=[]
    initial=None
    for att in range(repeats):
        for idx in (att%2,1-att%2):
            t=time.process_time()
            x=(dict(axis=0,rows=certify(box,E)) if idx==0 else make_receipt(box,E,o))
            z=check_receipt(box,E,o,x)
            assert z is not None
            times[idx].append(time.process_time()-t)
            sizes[idx].append(len(json.dumps(x,separators=(',',':'))))
            if initial is None:initial=z
            assert same(z,initial);check_witness(z,E,o)
            if att==0:ns.append((idx,len(x['rows']),x['axis']))
    return dict(cpu_s=[statistics.median(t) for t in times],receipt_bytes=[statistics.median(s) for s in sizes],
                axis_rows=sorted(ns),count=initial['count'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    r=random.Random(463);sl=collections.Counter()
    for _ in range(900):
        box=((-r.randrange(4),r.randrange(10)),(-r.randrange(4),r.randrange(10)))
        E=[(F(r.randrange(-8,9),r.randrange(1,6)),F(r.randrange(-8,9),r.randrange(1,6)),r.choice(list(OPS)),F(r.randrange(-27,28),r.randrange(1,5))) for _ in range(r.randrange(1,7))]
        g=[F(r.randrange(-5,6),r.randrange(1,6)) for _ in range(3)]
        w=make_receipt(box,E,g); z=check_receipt(box,E,g,w)
        c=check_receipt(box,E,g,dict(axis=0,rows=certify(box,E)))
        assert z is not None and c is not None and same(z,c)
        check_witness(z,E,g)
        sl[w['axis']]+=1
    tests=[
      ('charity capacity (authored cap)',((0,1600),(1,8)),[(25,-1250,'>=',20000),(1,-200,'<=',0)],(0,1,0)),
      ('skewed signed inequality',((-8500,8500),(-6,7)),[(3,-1250,'<=',20000),(-1,-200,'<=',0)],(5,-2,1)),
      ('balanced negative slopes',((-45,50),(-51,46)),[(3,-8,'<',90),(-1,-6,'>=',29)],(5,-2,1))]
    trials={}
    for title,box,E,o in tests:trials[title]=exercise(box,E,o,3)
    atomic(a.out,dict(route='projection_axis_receipt_performance',checks=900,axis_counts=dict(sl),measured=trials,
        caveat='Measured constructor+verification CPU within this process. Scope of correctness is unchanged. Witness tie-breaking may differ; both verified. No external licensing or model benchmark claim.'))
if __name__=='__main__':main()
