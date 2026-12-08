"""Four learned rational operations in bounded signed register files."""
import numpy as np

from discrete_fraction_runtime import presence,reduce
from discrete_rational_runtime import product_bits,rational


def magnitudes(a,b,c,d,route,backend):
    tables,gate,adder,enable=backend
    m,w=a.shape
    negative=np.zeros(m,dtype=np.uint8)
    n=np.zeros((m,2*w+1),dtype=np.uint8);den=n.copy();valid=np.zeros(m,dtype=np.int8)
    little=route<2
    if little.any():
        z,x,y,status,_=rational(a[little],b[little],c[little],d[little],route[little],*backend)
        negative[little]=z;n[little]=x;den[little]=y;valid[little]=status
    wide=~little
    if wide.any():
        inv=route[wide]==3
        lhs=np.where(inv[:,None],d[wide],c[wide])
        rhs=np.where(inv[:,None],c[wide],d[wide])
        top,carry1=product_bits(a[wide],lhs,adder,enable)
        bot,carry2=product_bits(b[wide],rhs,adder,enable)
        x,y,status,_=reduce(top,bot,tables,gate)
        n[wide]=x;den[wide]=y;valid[wide]=np.where((carry1|carry2)==0,status,-2)
    return negative,n,den,valid


def execute(signs,numerators,denominators,program,backend,routes,trace=False):
    if not all(isinstance(z,np.ndarray) for z in (signs,numerators,denominators,program,routes)):
        raise ValueError("arrays are required")
    if numerators.ndim!=3 or numerators.shape!=denominators.shape or signs.shape!=numerators.shape[:2]:
        raise ValueError("bad register shape")
    n,k,w=numerators.shape
    if not (1<=n<=4096 and 1<=k<=8 and 1<=w<=30):
        raise ValueError("register shape exceeds bound")
    if program.ndim!=3 or program.shape[0]!=n or program.shape[2]!=3 or not 1<=program.shape[1]<=12 or program.dtype.kind not in "iu":
        raise ValueError("bad typed plan")
    if any(z.dtype.kind not in "biu" or np.any((z!=0)&(z!=1)) for z in (signs,numerators,denominators)):
        raise ValueError("invalid bits")
    if routes.shape!=(4,2,2) or routes.dtype.kind not in "iu" or np.any((routes<0)|(routes>3)):
        raise ValueError("bad learned route")
    routes=routes.astype(np.uint8,copy=False)
    tables,gate,adder,enable=backend;tables.validate()
    total=k+program.shape[1]
    a=np.zeros((n,total,w),dtype=np.uint8);b=a.copy();s=np.zeros((n,total),dtype=np.uint8)
    a[:,:k]=numerators;b[:,:k]=denominators
    s[:,:k]=signs*presence(a[:,:k].reshape(-1,w),tables).reshape(n,k)
    code=np.where(presence(b[:,:k].reshape(-1,w),tables).reshape(n,k).all(1),1,-1).astype(np.int8)
    first=np.full(n,-1,dtype=np.int16);log=[]
    for t in range(program.shape[1]):
        live=np.flatnonzero(code==1)
        if not len(live):break
        op,o,p=program[live,t].T
        good=(op>=0)&(op<=3)&(o>=0)&(p>=0)&(o<k+t)&(p<k+t)
        wrong=live[~good];code[wrong]=-2;first[wrong]=t
        active=live[good]
        if not len(active):continue
        op,o,p=(q[good] for q in (op,o,p))
        zero=(op==3)&(presence(a[active,p],tables)==0)
        code[active[zero]]=-5;first[active[zero]]=t
        active=active[~zero]
        if not len(active):continue
        op,o,p=(q[~zero] for q in (op,o,p))
        ls,rs=s[active,o],s[active,p]
        route=routes[op,ls,rs]
        neg,top,den,stat=magnitudes(a[active,o],b[active,o],a[active,p],b[active,p],route,backend)
        flag=np.where(route<2,neg,rs)
        sg=(adder[ls,flag,0]&1)*presence(top,tables)
        over=(presence(top[:,:-w],tables)|presence(den[:,:-w],tables))!=0
        accept=(stat==1)&~over
        code[active[~accept]]=np.where(stat[~accept]!=1,-4,-3)
        first[active[~accept]]=t
        fresh=active[accept]
        a[fresh,k+t]=top[accept,-w:]
        b[fresh,k+t]=den[accept,-w:]
        s[fresh,k+t]=sg[accept]
        if trace:
            log.append((t,fresh.copy(),a[fresh,k+t].copy(),b[fresh,k+t].copy(),s[fresh,k+t].copy(),route[accept].copy()))
    ok=code==1
    return s[:,-1]*ok,np.where(ok[:,None],a[:,-1],0),np.where(ok[:,None],b[:,-1],0),code,first,log
