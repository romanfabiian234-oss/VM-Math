"""Cross-check the complete finite fiber certificate and deliberate corruptions."""
import argparse,collections,random
from fractions import Fraction as F
from pathlib import Path
from bounded_projection_receipt_v462 import certify,verify
from integer_box_projection_v461 import project
from experiment_queue import atomic
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    r=random.Random(4621);c=collections.Counter()
    for _ in range(620):
        box=((-r.randrange(7),r.randrange(8)),(-r.randrange(5),r.randrange(8)))
        E=[(F(r.randint(-7,7),r.randrange(1,5)),F(r.randint(-7,7),r.randrange(1,6)),r.choice(['>','<','>=','<=','=']),F(r.randint(-17,17),r.randrange(1,5))) for _ in range(r.randrange(6))]
        o=(r.randrange(-4,5),r.randrange(-4,5),r.randrange(-4,5))
        receipt=certify(box,E);verified=verify(box,E,o,receipt)
        assert verified==project(box,E,o), (box,E,o,receipt,verified)
        assert verify(box,E,o,receipt[1:]) is None
        invalid=list(receipt);z=list(invalid[0]);z[3]=-1;invalid[0]=z
        assert verify(box,E,o,invalid) is None
        invalid=list(receipt);z=list(invalid[0]);z[0]+=1;invalid[0]=z
        assert verify(box,E,o,invalid) is None
        if verified['count']:
            ix=next(k for k,(x,lo,hi,L,R) in enumerate(receipt) if lo<=hi)
            invalid=list(receipt);z=list(invalid[ix]);z[1]+=1;invalid[ix]=z
            assert verify(box,E,o,invalid) is None
            assert verify(box,E,o,receipt)['count']==verified['count']
            c['omitted_feasible_endpoint_rejected']+=1
        c[verified['state']]+=1
    edu=[(25,-1250,'>=',20000),(1,-200,'<=',0)]
    box=((0,1600),(1,8));o=(0,1,0)
    rr=certify(box,edu);out=verify(box,edu,o,rr)
    assert out['count']==753 and out['bounds']==(6,8)
    atomic(a.out,dict(route='separate_bounded_projection_receipt_verification',checks=dict(c),trials=620,
        authored_capacity_count=out['count'],scope='Verifier checks complete integer fiber coverage, endpoint feasibility and dual blockers. Facts and declared box are caller inputs, not grounded automatically.'))
if __name__=='__main__':main()
