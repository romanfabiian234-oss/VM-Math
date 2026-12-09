"""Strict witness for weak reverse claims, with exactly checked inner box cover."""
import argparse,hashlib,itertools,json,math
from fractions import Fraction as Q
from pathlib import Path
from audit_pvs_paired_polynomial_domains_v340 import get,exact,BLOB
from audit_flyspeck_bernstein_hol_syntax_v333 import bernstein,boxes,halves,product,plus

def encode(e,v):
    z=(0,)*len(v)
    if isinstance(e,Q):return {z:e}
    if isinstance(e,str):return {tuple(int(k==e) for k in v):Q(1)}
    t,x,*args=e;a=encode(x,v)
    if t=="--":return plus({},a,Q(-1))
    if t=="pow":
        p={z:Q(1)}
        for _ in range(args[0]):p=product(p,a)
        return p
    b=encode(args[0],v)
    if t=="*":return product(a,b)
    if t=="/":
        if set(b)!={z} or not b[z]:raise ValueError("division domain")
        return plus({},a,1/b[z])
    return plus(a,b,Q(1) if t=="+" else Q(-1))

def cover(q,domain,strict):
    d=tuple(max(a[i] for a in q) for i in range(len(domain)))
    if math.prod(a+1 for a in d)>2000:raise ValueError("tensor cap")
    stack=[((),domain,bernstein(q,domain,d))];proof={};cost=0
    while stack and cost<511:
        k,x,b=stack.pop();cost+=1
        s=min(b.values())
        if s>0 or (s==0 and not strict):
            proof[k]=x,s;continue
        if len(k)>=16:return False,cost
        score=[]
        for i,n in enumerate(d):
            if not n:continue
            u,v=halves(b,d,i)
            score.append((min(min(u.values()),min(v.values())),int(sum(y==i for y,_ in k)==0),-i,i,u,v))
        if not score:return False,cost
        *_,i,u,v=max(score,key=lambda s:s[:3]);xx=boxes(x,i)
        stack.extend(((k+((i,1),),xx[1],v),(k+((i,0),),xx[0],u)))
    if stack:return False,cost
    def check(k,x):
        if k in proof:
            a=min(bernstein(q,x,d).values())
            assert proof[k]==(x,a) and (a>0 or (not strict and a==0))
            return 1
        t={j[len(k)][0] for j in proof if len(j)>len(k) and j[:len(k)]==k}
        assert len(t)==1
        h=t.pop()
        return sum(check(k+((h,i),),y) for i,y in enumerate(boxes(x,h)))
    assert check((),domain)==len(proof)
    return True,cost

def audit(path):
    data=path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=BLOB:raise ValueError("wrong source")
    s=data.decode();out=[]
    for name in ("crespo2","crespo3"):
        a,small,g=get(s,name+"a_");b,big,h=get(s,name+"b_")
        assert not a and b and len(small)==len(big) and not g[2] and not h[2] and h[:2]==g[:2][::-1]
        v=tuple(sorted(small));dom=tuple(small[k] for k in v)
        q=plus(encode(g[1],v),encode(g[0],v),Q(-1))
        ok,n=cover(q,dom,g[2])
        samples=tuple(Q(i,8) for i in (0,8,4,2,6,1,3,5,7))
        wit=None;found=0
        for j,ss in enumerate(itertools.product(samples,repeat=len(v)),1):
            w={k:big[k][0]+t*(big[k][1]-big[k][0]) for k,t in zip(v,ss)}
            val=exact(g[0],w)-exact(g[1],w)
            if val>0 and any(not lo<=w[k]<=hi for k,(lo,hi) in small.items()):
                independently=sum((c*math.prod(w[k]**m for k,m in zip(v,ex)) for ex,c in q.items()),Q(0))
                assert independently==-val and all(lo<=w[k]<=hi for k,(lo,hi) in big.items())
                wit=val;found=j;break
        out.append(dict(full_inner_certificate=ok,boxes_checked=n,strict_outer_witness=wit is not None,
                        witness_examined=found or 9**len(v),exact_pair_verified=ok and wit is not None))
    return dict(git_blob=BLOB,source_sha256=hashlib.sha256(data).hexdigest(),cases=2,
        verified_pairs=sum(z["exact_pair_verified"] for z in out),anonymous_results=out,fit_admitted=False)
if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--source",type=Path,required=True);a.add_argument("--out",type=Path,required=True);a.add_argument("--threads",type=int,required=True)
    v=a.parse_args();assert v.threads==1
    v.out.write_text(json.dumps(audit(v.source),indent=2,sort_keys=True)+"\n")
