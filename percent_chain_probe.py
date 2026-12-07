"""Compare the percentage solver with enumerating every interpretation."""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
import json
from random import Random
from time import process_time
from percent_chain import solve


def oracle(rows,amount,known):
    values=set()
    for seq in product(*(('initial','current') if b=='either' else (b,) for p,b in rows)):
        total=Q(1)
        for (p,_),b in zip(rows,seq):
            rate=p/100
            total=total*(1+rate) if b=='current' else total+rate
            if total<0:
                break
        else:
            if known=='initial':
                values.add(total*amount)
            elif total==0 and amount==0:
                return 'unidentified_positive',()
            elif total>0 and amount>0:
                values.add(amount/total)
    return ('proved' if len(values)==1 else 'ambiguous' if values else 'inconsistent'),tuple(sorted(values))


def run():
    rng=Random(113389)
    start=process_time()
    counts=Counter()
    wrongful=0
    for n in range(360):
        rows=tuple((Q(rng.choice((-100,-50,-25,-15,0,5,10,20,25,40,50))*rng.choice((1,2)),2),
                    rng.choice(('initial','current','either'))) for _ in range(1+n%8))
        a=Q(rng.randrange(1,300),rng.randrange(1,10))
        for known,val in (('initial',a),('final',a),('final',Q(0))):
            r=solve(rows,val,known=known)
            assert (r.status,r.values)==oracle(rows,val,known)
            counts[r.status]+=1
            fixed=tuple((x,'current' if b=='either' else b) for x,b in rows)
            wrongful+=r.status=='ambiguous' and solve(fixed,val,known=known).status=='proved'
    return dict(seed=113389,independent_checks=1080,counts=counts,
                wrong_uniqueness_all_current=wrongful,cpu_seconds=process_time()-start)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
