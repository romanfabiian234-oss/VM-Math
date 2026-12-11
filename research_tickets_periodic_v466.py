"""Proof receipts of cost comparison for exact integer demand."""
import argparse
from math import lcm
from fractions import Fraction as F
from pathlib import Path
from random import Random
from experiment_queue import atomic

def sgn(x): return int(x>0)-int(x<0)
def batch_cost(n, plan):
    size, rate, fixed=plan
    return fixed+rate*((n+size-1)//size)

def gap(n,plans,mode):
    a,b=plans
    if mode=='batch':return batch_cost(n,a)-batch_cost(n,b)
    return F(a[1]*n,a[0])+a[2]-F(b[1]*n,b[0])-b[2]

def receipt(plans,mode):
    mod=lcm(*(p[0] for p in plans)) if mode=='batch' else 1
    a,b=plans
    slope=mod*(F(a[1],a[0])-F(b[1],b[0]))
    offsets=[gap(r,plans,mode) for r in range(mod)]
    return mod,slope,offsets

def prove(plans,a,b):
    """For each residue, prove identical sign forever or find its first counterexample.
    Affine sign can only change at the two integers adjacent to its exact root.
    """
    mod=lcm(a[0],b[0]); witness=None; identical_residues=0
    for r in range(mod):
        coeff=[]
        for m,d,off in (a,b):
            coeff.append((d*(mod//m),off[r%m]+d*(r//m)))
        cand={0}
        for d,e in coeff:
            if d:
                cross=-e/d; q=cross.numerator//cross.denominator
                cand.update(i for i in (q-1,q,q+1,q+2) if i>=0)
        q=next((q for q in sorted(cand) if sgn(coeff[0][0]*q+coeff[0][1])!=sgn(coeff[1][0]*q+coeff[1][1])),None)
        if q is None:identical_residues+=1
        else:
            n=r+q*mod
            witness=n if witness is None else min(n,witness)
    if witness is not None: assert sgn(gap(witness,plans,'batch'))!=sgn(gap(witness,plans,'prorated'))
    return witness,identical_residues

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    root=((25,2,0),(25,1,10)); rb=receipt(root,'batch'); rp=receipt(root,'prorated')
    first,same=prove(root,rb,rp)
    assert first==226 and same==1 and all(gap(i,root,'batch')==0 for i in range(226,251))
    assert gap(225,root,'batch')==-1 and gap(251,root,'batch')==1 and gap(250,root,'prorated')==0
    rng=Random(466); families=0; disagree=0; comparisons=0
    for _ in range(600):
        plans=[(rng.randint(1,13),rng.randint(0,20),rng.randint(0,35)) for j in range(2)]
        rb=receipt(plans,'batch'); rp=receipt(plans,'prorated')
        first,_=prove(plans,rb,rp)
        brute=None
        for n in range(400):
            q,r=divmod(n,rb[0])
            assert gap(n,plans,'batch')==q*rb[1]+rb[2][r]
            if brute is None and sgn(gap(n,plans,'batch'))!=sgn(gap(n,plans,'prorated')):brute=n
            comparisons+=1
        if first is not None and first<400:assert first==brute
        else:assert brute is None
        disagree+=int(first is not None)
        families+=1
    atomic(a.out,dict(route='exact_residue_tie_scope',source='MAP_HE14',source_prorated_tie=250,
       authored_batches_tie=[226,250],first_disagreement=226,extrapolation_families=families,
       disagreement_families=disagree,exact_membership_comparisons=comparisons,
       note='Only prorated reading is in the published rubric; fixed full-batch purchase is an authored contrast, not an alternative source label.'))
if __name__=='__main__':main()
