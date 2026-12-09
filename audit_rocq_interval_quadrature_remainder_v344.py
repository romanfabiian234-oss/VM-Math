"""Verified midpoint quadrature against the same documented Rocq integral."""
import argparse,json,statistics,time
from fractions import Fraction as Q
from pathlib import Path
from audit_rocq_interval_documented_integral_v343 import PI,root,angle,outward,enclosure
from audit_flyspeck_elementary_box_v336 import mul,reciprocal

def con(n):return Q(n),Q(n)
def plus(a,b):return outward((a[0]+b[0],a[1]+b[1]))
def times(a,b):return outward(mul(a,b))
def inv(a):return outward(reciprocal(a))
def jadd(a,b):return tuple(plus(x,y) for x,y in zip(a,b))
def jmul(a,b):
    x,y,z=a;X,Y,Z=b
    return (times(x,X),plus(times(y,X),times(x,Y)),
       plus(plus(times(z,X),times(con(2),times(y,Y))),times(x,Z)))
def compose(j,value,d1,d2):
    x,y,z=j
    return value,times(d1,y),plus(times(d2,times(y,y)),times(d1,z))
def jroot(j):
    a=j[0];r=(root(a[0])[0],root(a[1])[1])
    d=inv(times(con(2),r))
    d2=times(con(-1),inv(times(con(4),times(times(r,r),r))))
    return compose(j,r,d,d2)
def jatan(j):
    a=j[0];r=(angle(a[0])[0],angle(a[1])[1])
    m=inv(plus(con(1),times(a,a)))
    d2=times(con(-2),times(a,times(m,m)))
    return compose(j,r,m,d2)
def jinv(j):
    u=inv(j[0]);v=times(u,u)
    return compose(j,u,times(con(-1),v),times(con(2),times(v,u)))

def fn(x):
    m=(x,con(1),con(0));sq=jmul(m,m)
    one=(con(1),con(0),con(0));two=(con(2),con(0),con(0))
    s=jroot(jadd(sq,two))
    return jmul(jatan(s),jinv(jmul(s,jadd(sq,one))))

def needle(x):
    l,h=root(x*x+2)
    return times((angle(l)[0],angle(h)[1]),inv(times((l,h),con(1+x*x))))

def midpoint(n):
    lo=hi=Q(0);h=Q(1,n)
    for j in range(n):
        a,b=Q(j,n),Q(j+1,n)
        _,_,d=fn((a,b))
        err=max(abs(d[0]),abs(d[1]))*h**3/24
        z,w=needle((a+b)/2)
        lo+=h*z-err;hi+=h*w+err
    return outward((lo,hi))
def verify(bounds):
    a,b=bounds
    l,u=Q(5,96)*PI[0]**2,Q(5,96)*PI[1]**2
    e=Q(1,1000)
    return a>=u-e and b<=l+e

def audit():
    # Check an elementary exact derivative identity before using the jet.
    j=((Q(2),Q(3)),con(1),con(0))
    ds=jmul(j,j)
    assert ds[1]==(Q(4),Q(6)) and ds[2]==(Q(2),Q(2))
    methods={"rectangle":enclosure,"midpoint":midpoint}
    out={}
    for k,f in methods.items():
        rows=[]
        for n in (4,8,16,32,64,128,256,512,1024):
            v=f(n);ok=verify(v);rows.append((n,float(v[1]-v[0]),ok))
            if ok:
                assert f(n)==v
                break
        out[k]=rows
    n={m:rows[-1][0] for m,rows in out.items()}
    assert all(rows[-1][2] for rows in out.values())
    times_ms={m:[] for m in methods}
    for k in range(7):
        for m in (("rectangle","midpoint") if k%2==0 else ("midpoint","rectangle")):
            angle.cache_clear()
            t=time.process_time_ns();v=methods[m](n[m])
            assert verify(v)
            times_ms[m].append((time.process_time_ns()-t)/1e6)
    return dict(coverage=out,first_passing_box_counts=n,median_cpu_ms={k:statistics.median(a) for k,a in times_ms.items()},
        repetitions=7,exact_both=True,source_cases=1,fit_admitted=False)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n")
