"""Unit-sensitive math cases independently derived from OpenStax §2.5 exercises."""
import argparse,operator,random
from fractions import Fraction as F
from pathlib import Path
from experiment_queue import atomic
from affine_domain_threshold_v456 import interval,extremum
OPS={'<':operator.lt,'<=':operator.le,'>':operator.gt,'>=':operator.ge,'=':operator.eq}
def holds(x,facts):return all(OPS[r](F(a)*x,F(b)) for a,r,b in facts)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    rows=[]
    # Amounts encoded as exact fractions from source; formulas transcribed by reviewer.
    cases=[
      (346,45,'<=',900,'max','1','20'),
      (349,'3.79','<=',20,'max','1','5'),
      (350,'10.55','<=',60,'max','1','5'),
      (351,'17.50','>=',1500,'min','1','86'),
      (352,'.06','>',3300-2400,'min','0.01','15000.01'),
      (353,'.04','>=',4150-3475,'min','0.01','16875'),
      (354,'.035','>=',62000-48000,'min','0.01','400000'),
      (355,'.15','>',83000-66500,'min','0.01','110000.01'),
      (356,'2.20','<=',F('60')-F('24.80'),'max','1','16'),
      (357,'.15','<=',F('56.60')-F('17.50'),'max','1','260'),
      (358,'5.49','<=',F('100')-F('49.99'),'max','1','9'),
      (359,'32.50','<=',1500-350,'max','1','35'),
      (360,45,'>=',960+1200,'min','1','48'),
      (366,175,'>=',120+950+2*1140-1810,'min','1','9'),
    ]
    for i,c,r,b,mode,q,e in cases:
        facts=[(1,'>=',0),(c,r,b)]
        g=extremum(facts,mode,q); h=extremum(facts,mode)
        assert g==('certified',F(e))
        assert holds(g[1],facts) and not holds(g[1]+(F(q) if mode=='max' else -F(q)),facts)
        if h[0]=='finite_not_attained':
            assert not holds(h[1],facts)
            assert all(holds(h[1]+F(1,k),facts) for k in range(1,100))
        if h[0]=='certified':assert holds(h[1],facts)
        rows.append(dict(exercise=i,objective=mode,grid=q,grid_answer=str(g[1]),
                         continuous_status=h[0],continuous_boundary=str(h[1]),
                         prior_domain='declared locally; do not assert the author requires cent precision'))
    checks=0;rng=random.Random(45617)
    for _ in range(600):
        q=F(rng.randrange(1,6),rng.randrange(1,6))
        f=[(1,'>=',-20),(1,'<=',20)]
        f+=[(F(rng.randint(-8,8),rng.randint(1,5)),rng.choice(list(OPS)),F(rng.randint(-33,33),rng.randint(1,9))) for _ in range(3)]
        enumerated=[q*i for i in range(-105,106) if holds(q*i,f)]
        for m in ('min','max'):
            actual=extremum(f,m,q)
            expected=('certified',(min if m=='min' else max)(enumerated)) if enumerated else ('inconsistent',None)
            assert actual==expected
            checks+=1
        domain=interval(f)
        # Fractional-grid and rational-domain exact comparisons on a second, denser test surface.
        for den in (7,13,47):
            for n in range(-25,26):
                z=F(n,den)
                if domain is None:membership=False
                else:
                    l,h=domain
                    membership=(l is None or z>l[0] or (z==l[0] and l[1])) and (h is None or z<h[0] or (z==h[0] and h[1]))
                assert membership==holds(z,f)
    atomic(a.out,dict(route='declared_unit_grid_thresholds',bounded_checks=checks,rational_membership_checks=600*3*51,roots=rows,
        source='https://openstax.org/books/intermediate-algebra/pages/2-5-solve-linear-inequalities',
        limitation='Manual text math; count vs currency grid chosen explicitly; no pricing rules or model accuracy claims.'))
if __name__=='__main__':main()
