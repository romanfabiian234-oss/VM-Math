"""Test exact output under rational rescaling, permutations and repeated guards."""
from collections import Counter
from fractions import Fraction as Q
from random import Random
from time import process_time
import json
from affine_box import affine as A,minimize,verify


def run():
    begin=process_time()
    rng=Random(80571)
    b=((Q(-1),Q(2)),(Q(-2),Q(1)))
    categories=Counter()
    for i in range(240):
        seed=(Q(rng.randint(-15,29),17),Q(rng.randint(-31,15),17))
        p={(2,0):rng.randint(-3,3),(1,1):rng.randint(-3,3),(0,2):rng.randint(-3,3),
           (1,0):Q(1,13),(0,1):Q(-1,17)}
        cs=[]
        for j in range(1+i%4):
            a,d=rng.randint(-4,4),rng.randint(-4,4)
            c=-a*seed[0]-d*seed[1]+rng.choice((0,0,Q(-1,991),Q(1,991)))
            cs.append(A(a,d,c))
        state=minimize(p,b,cs)
        assert verify(p,b,cs,state)
        mod=[{k:v*s for k,v in g.items()} for g in cs
             if (s:=Q(rng.randint(1,37),rng.randint(1,61)))]
        mod.extend((cs[-1],A(0,0,i)))
        rng.shuffle(mod)
        translated=minimize(p,b,mod)
        assert verify(p,b,mod,translated) and translated==state,(cs,mod,state,translated)
        categories['empty' if not state.point else 'nonempty']+=1
    return {'seed':80571,'counts':categories,'pairs':240,'cpu_seconds':process_time()-begin}


if __name__=="__main__":
    print(json.dumps(run(),indent=2))
