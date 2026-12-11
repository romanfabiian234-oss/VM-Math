"""Expert human implicit tasks: validate requested variable block and answer type."""
import argparse,itertools
from fractions import Fraction as F
from pathlib import Path
from sympy import symbols,Matrix,cos,sqrt,sin,pi,simplify,log
from experiment_queue import atomic

x,y,z,u,v=symbols('x y z u v',real=True)
def evaluate(e,V,P,target):
    J=Matrix(e).jacobian(V).subs(dict(zip(V,P)))
    assert Matrix(e).subs(dict(zip(V,P)))==Matrix.zeros(len(e),1)
    T=[i for i,t in enumerate(V) if t in target];A=[i for i,t in enumerate(V) if t not in target]
    M=J[:,T];B=-J[:,A];assert M.rows==M.cols
    if M.det()==0:
        impossible=M.row_join(B).rank()>M.rank()
        return 'no_c1_graph' if impossible else 'inconclusive',M,B,None
    S=M.inv()*B;assert M*S==B
    return 'locally_c1',M,B,S

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    E=[x**3+3*x*y*z+z*z*y-4*y-5*z+4]
    a1=[evaluate(E,[x,y,z],[1,1,1],[w]) for w in [x,y,z]]
    assert [q[0] for q in a1]==['locally_c1','no_c1_graph','no_c1_graph'] and a1[0][3]==Matrix([[0,0]])
    F0=[sqrt(x*x+y*y+z**4)-cos(y)-cos(z)]
    a2=[evaluate(F0,[x,y,z],[2,0,0],[w]) for w in [x,y]]
    assert [q[0] for q in a2]==['locally_c1','no_c1_graph'] and a2[0][3]==Matrix([[0,0]])
    G=[x*x*y+3*y+z**3-z-8,2*x+2*y+cos(x*z)-7]
    a3=[evaluate(G,[x,y,z],[1,2,0],w) for w in [(x,y),(x,z),(y,z)]]
    assert [q[0] for q in a3]==['no_c1_graph','locally_c1','locally_c1']
    assert a3[2][3]==Matrix([-1,0])
    H=[x*y*y+x*v-u*v*z-1,u*x+y*v*z+u*z-3]
    a4=evaluate(H,[x,y,z,u,v],[1,1,1,1,1],[u,v]);assert a4[0]=='locally_c1' and a4[3][:,0]==Matrix([2,-5])
    K=[x*y*y-x*z+u*y-1,y*u*u-z,u*x+y*z+u-3]
    a5=evaluate(K,[x,y,z,u],[1,1,1,1],[x,y,z]);assert a5[0]=='locally_c1'
    a6=evaluate([x**4+y**4+z**4+x*y*z-17],[x,y,z],[0,1,2],[x])
    assert a6[3]==Matrix([[-2,-16]])
    point=(F(101,100),F(99,50));estimate=-2*(point[0]-1)-16*(point[1]-2)
    assert estimate==F(3,10)
    V=lambda x:x**4+point[0]**4+point[1]**4+x*point[0]*point[1]-17
    # Local evaluated equation excludes the linear estimate from being exact.
    assert V(estimate)!=0 and V(F(1,4))*V(F(7,20))<0
    a7=evaluate([x*x*z**3+y*sin(pi*x)+y*y],[x,y,z],[1,1,-1],[z])
    assert simplify(a7[3][0]-(pi+2)/3)==0
    circle=[evaluate([x*x+y*y-1],[x,y],[F(3,5),k*F(4,5)],[y])[3][0] for k in (1,-1)]
    assert circle==[-F(3,4),F(3,4)]
    atomic(a.out,dict(route='independent_expert_implicit_role_binding',counts=dict(independent_source_roots=8,variable_dependent_outcomes=3,strongly_rejected_C1_cases=4),
      notes='Toronto MAT237Y1 §3.1 problems 1–5, UBC CLP §2.11 exercise 3 and CLP 3 linear approximation exercises 26–27. Root and Jacobian both checked. Singular blocks reject C1 only when the required derivative linear equations are inconsistent, not merely when a determinant vanishes. UBC approximation target was deliberately not treated as an exact root; branch-specific slopes on a circle cannot collapse to a global x-only slope. Source prose and individual answer keys not exported in the report.'))
if __name__=='__main__':main()
