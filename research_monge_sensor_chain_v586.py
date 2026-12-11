"""Subquadratic exact minimax sample-site layout via a proved Monge transition."""
import argparse
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from random import Random
from statistics import median
from time import process_time_ns
from experiment_queue import atomic
from research_noisy_lipschitz_sensor_sites_v584 import optimum as original

def active(P,K):
    n=len(P);p=[v-K*x for x,v in P];q=[v+K*x for x,v in P];left=[True]*n
    m=None
    for i in range(n):
        if m is not None and m<=p[i]:left[i]=False
        m=p[i] if m is None else min(m,p[i])
    right=[True]*n;m=None
    for i in reversed(range(n)):
        if m is not None and m<=q[i]:right[i]=False
        m=q[i] if m is None else min(m,q[i])
    A=[i for i in range(n) if left[i] and right[i]];assert A
    assert all(p[i]>p[j] and q[i]<q[j] for i,j in zip(A,A[1:]))
    return A
def scaled(P,K,a,b):
    p=[v-K*x for x,v in P];q=[v+K*x for x,v in P]
    L=[-K*x*x/2-u*x for (x,v),u in zip(P,p)]
    R=[-K*x*x/2+u*x for (x,v),u in zip(P,q)]
    A=[v*(x-a)+K*(x-a)**2/2 for x,v in P]
    Z=[v*(b-x)+K*(b-x)**2/2 for x,v in P]
    D=lcm(*(w.denominator for w in p+q))
    div=F(1,4*K*D*D)
    scale=lcm(div.denominator,*(z.denominator for z in L+R+A+Z))
    f=lambda arr,s:[int(x*s) for x in arr]
    U=f(p,D);V=f(q,D);li,ri,dpi,tail=[f(w,scale) for w in [L,R,A,Z]]
    c=int(div*scale);assert c>0
    def edge(i,j):
        z=V[j]-U[i]
        return li[i]+ri[j]-c*z*z
    return edge,dpi,tail,scale

def solve(P,K,a,b,n,fast):
    if K==0:return min(e for x,e in P)*(b-a),0,len(P)
    P=[P[i] for i in active(P,K)];N=len(P);n=min(n,N)
    edge,dp,last,S=scaled(P,K,a,b)
    ans=min(x+v for x,v in zip(dp,last));visits=0
    for k in range(2,n+1):
        future=[None]*N;opt=[None]*N
        def fill(j,lo,hi):
            nonlocal visits
            hit=None
            for i in range(lo,min(hi,j-1)+1):
                assert dp[i] is not None
                z=dp[i]+edge(i,j)
                if hit is None or z<hit:hit=z; opt[j]=i
                visits+=1
            assert hit is not None;future[j]=hit
        def divide(lo,hi,u,v):
            if lo>hi:return
            j=(lo+hi)//2;fill(j,u,v);arg=opt[j]
            divide(lo,j-1,u,arg);divide(j+1,hi,arg,v)
        if fast:divide(k-1,N-1,k-2,N-2)
        else:
            for j in range(k-1,N):fill(j,k-2,N-2)
        assert all(opt[i]<=opt[i+1] for i in range(k-1,N-1))
        ans=min(ans,min(future[i]+last[i] for i in range(k-1,N)))
        dp=future
    return F(ans,S),visits,N

def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
    g=Random(585)
    for _ in range(375):
        b=F(22);A=F(0);P=[(F(j),F(g.randrange(60),7)) for j in sorted(g.sample(range(23),g.randint(2,17)))]
        K=F(g.randrange(14),6);k=g.randint(1,len(P))
        x=solve(P,K,A,b,k,True);y=solve(P,K,A,b,k,False)
        assert x[0]==y[0]==original(P,K,A,b,k)[0]
    result={}
    for n in (64,256,1024):
        t={False:[],True:[]};counts={False:[],True:[]}
        for j in range(5):
            K=F(2);a=F(0);b=F(n+2)
            # All cones nondominated: variations < slope times the nearest grid distance.
            P=[(F(i+1),F(g.randrange(17),16)) for i in range(n)]
            s={}
            for fast in ((False,True) if j%2 else (True,False)):
                q=process_time_ns();s[fast]=solve(P,K,a,b,12,fast)
                t[fast].append((process_time_ns()-q)/1e6);counts[fast].append(s[fast][1])
            assert s[True][0]==s[False][0] and s[True][2]==s[False][2]==n
        result[n]=dict(median_cpu_ms={'dense':median(t[False]),'monge':median(t[True])},median_transitions={'dense':median(counts[False]),'monge':median(counts[True])})
    atomic(args.out,dict(route='exact_monge_sample_site_minimax',correctness_catalogues=375,bench=result,
      proof='Globally dominated cones may be replaced by their dominators without extra sites. Remaining sorted sites have p_i=e_i-Kx_i decreasing and q_i=e_i+Kx_i increasing. Integral edge C_ij equals L_i+R_j-(q_j-p_i)^2/(4K), so its cross difference is (p_i-p_i′)(q_j-q_j′)/(2K)≤0 on ordered valid indices. The leftmost minimizing predecessor is monotone, yielding exact divide-and-conquer row minima on the triangular state domain. Common integer scaling treats both baselines identically. Timing is paired CPU time on synthetic nondominated catalogues, not language-model latency.'))
if __name__=='__main__':main()
