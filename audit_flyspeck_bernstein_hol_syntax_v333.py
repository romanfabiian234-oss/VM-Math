"""Inert author polynomial panel: exact rational Bernstein box certificates."""
import argparse, collections, hashlib, itertools, json, math, re
from fractions import Fraction as F
from pathlib import Path

SOURCE_BLOB="3ab03c920184adda1d94545c304338671e029193"
CASE=("schwefel","rd","caprasse","lv","butcher","magnetism","heart")
TOKEN=re.compile(r"\s+|--|[#&][0-9]+(?:\.[0-9]+)?|[0-9]+|x[1-8]|pow|[()*/+-]")
MAX_CELLS=127
class Reject(ValueError):pass

def product(p,q):
    out=collections.defaultdict(F)
    for a,x in p.items():
        for b,y in q.items():out[tuple(i+j for i,j in zip(a,b))]+=x*y
    return {a:x for a,x in out.items() if x}

def plus(p,q,k=F(1)):
    out=dict(p)
    for e,v in q.items():out[e]=out.get(e,F(0))+v*k
    return {e:v for e,v in out.items() if v}

def parse(s,n):
    s=s.strip()
    pos=0;tokens=[]
    for m in TOKEN.finditer(s):
        if m.start()!=pos:raise Reject("unsupported HOL token")
        pos=m.end()
        if not m[0].isspace():tokens.append(m[0])
    if pos!=len(s):raise Reject("unconsumed HOL text")
    z=(0,)*n
    j=0
    # HOL Light parser.ml puts prefix application above every infix.
    # From arith.ml and realax.ml: +16/right, -18/left, *20/right, /22/left, pow24/left.
    # See the independently pinned upstream parser in the experiment report.
    def expr(rank=0):
        nonlocal j
        if j>=len(tokens):raise Reject("unexpected end")
        t=tokens[j];j+=1
        if t=="(":
            ans=expr()
            if j>=len(tokens) or tokens[j]!=")":raise Reject("unclosed grouping")
            j+=1
        elif t=="--":
            ans=plus({},expr(25),F(-1))
        elif t.startswith(("&","#")):
            ans={z:F(t[1:])}
        elif t.startswith("x") and int(t[1:])<=n:
            ans={tuple(int(k==int(t[1:])-1) for k in range(n)):F(1)}
        else:raise Reject("unsupported term")
        while j<len(tokens):
            op=tokens[j];prio={"+":16,"-":18,"*":20,"/":22,"pow":24}.get(op,0)
            if prio<=rank:break
            j+=1
            if op=="pow":
                if j>=len(tokens) or not tokens[j].isdigit() or int(tokens[j])>8:raise Reject("unsupported exponent")
                m=int(tokens[j]);j+=1
                a={z:F(1)}
                for _ in range(m):a=product(a,ans)
                ans=a
            else:
                b=expr(prio-1 if op in ("+","*") else prio)
                if op=="+":ans=plus(ans,b)
                elif op=="-":ans=plus(ans,b,F(-1))
                elif op=="*":ans=product(ans,b)
                elif set(b)=={z} and b[z]:ans=plus({},ans,1/b[z])
                else:raise Reject("nonconstant division")
            if len(ans)>600:raise Reject("polynomial cap")
        return ans
    ans=expr()
    if j!=len(tokens):raise Reject("trailing HOL tokens")
    return ans

def constant(t):
    z=parse(t,0)
    if set(z)-{()}:raise Reject("not constant")
    return z.get((),F(0))

def grab(text,name,kind):
    pat=r"(?:^|\band\s+|\blet\s+)"+name+"_"+kind+r"\s*=\s*`([^`]+)`"
    if kind=="dom":pat+=r"\s*,\s*`([^`]+)`"
    matches=re.findall(pat,text,re.M)
    if len(matches)!=1:raise Reject("ambiguous physical source binding")
    return matches[0]

def domain(s):
    q=s.strip()
    if not (q.startswith("[") and q.endswith("]")):raise Reject("unsupported domain")
    return tuple(constant(x) for x in q[1:-1].split(";"))

def axes(d):
    return itertools.product(*(range(x+1) for x in d))

def bernstein(p,box,d):
    """Map each power monomial with exact binomial coefficients on a box."""
    out={}
    # Expand x_i=a_i+(b_i-a_i)t_i into the power basis on [0,1].
    zp=collections.defaultdict(F)
    for m,c in p.items():
        for j in axes(m):
            v=math.prod(math.comb(mi,ji)*a**(mi-ji)*(b-a)**ji for mi,ji,(a,b) in zip(m,j,box))
            if v:zp[j]+=c*v
    for k in axes(d):
        out[k]=sum((v*math.prod(F(math.comb(ki,ji),math.comb(di,ji)) for ji,ki,di in zip(j,k,d))
                  for j,v in zp.items() if v and all(ji<=ki for ji,ki in zip(j,k))),F(0))
    return out

def halves(q,d,i):
    """De Casteljau at exactly 1/2 independently applied to each coefficient line."""
    lo={};hi={}
    for x in axes(tuple(0 if k==i else v for k,v in enumerate(d))):
        ids=[x[:i]+(j,)+x[i+1:] for j in range(d[i]+1)]
        col=[q[j] for j in ids]
        l=[col[0]];r=[col[-1]]
        while len(col)>1:
            col=[(a+b)/2 for a,b in zip(col,col[1:])]
            l.append(col[0]);r.append(col[-1])
        lo.update(zip(ids,l));hi.update(zip(ids,reversed(r)))
    return lo,hi

def interval(p,box):
    low=F(0);high=F(0)
    for m,c in p.items():
        l=h=c
        for e,(x,y) in zip(m,box):
            a,b=sorted((x**e,y**e))
            if e and not e%2 and x<=0<=y:a=F(0)
            l,h=min(l*a,l*b,h*a,h*b),max(l*a,l*b,h*a,h*b)
        low+=l;high+=h
    return low,high

def boxes(box,i):
    a,b=box[i];m=(a+b)/2
    return (box[:i]+((a,m),)+box[i+1:],box[:i]+((m,b),)+box[i+1:])

def certify(p,box,cap=MAX_CELLS):
    d=tuple(max(m[i] for m in p) for i in range(len(box)))
    if math.prod(v+1 for v in d)>2500:raise Reject("coefficient tensor cap")
    root=bernstein(p,box,d)
    queue=[(box,root,(),(0,)*len(box))]
    checked=0;leaves=[];failed=0;largest=max(d)
    def gain(q,i):
        a,b=halves(q,d,i)
        return min(min(a.values()),min(b.values())),a,b
    while queue and checked<cap:
        b,q,path,used=queue.pop()
        checked+=1
        if min(q.values())>0:
            leaves.append((path,b,min(q.values())))
            continue
        ids=[i for i,di in enumerate(d) if di]
        if not ids or len(path)>=10:
            failed+=1;continue
        # Minimize uncertainty, with balanced tie-breaking. Do not inspect labels.
        axis=max(ids,key=lambda i:(max(q[k] - q[k[:i]+(k[i]+1,)+k[i+1:]] for k in q if k[i]<d[i])
                                    -min(q[k] - q[k[:i]+(k[i]+1,)+k[i+1:]] for k in q if k[i]<d[i]),-used[i],-i))
        _,l,r=gain(q,axis);bl,br=boxes(b,axis)
        uu=tuple(v+int(i==axis) for i,v in enumerate(used))
        queue.append((br,r,path+((axis,1),),uu));queue.append((bl,l,path+((axis,0),),uu))
    ok=not queue and not failed
    if ok:
        # Internal certificates are dyadic paths. Verify complete prefix coverage,
        # exact original root-to-leaf boxes, and recompute each bound independently.
        cover={path for path,_,_ in leaves}
        assert len(cover)==len(leaves)
        def replay(path,w):
            if path in cover:
                val=next((b,l) for pth,b,l in leaves if pth==path)
                assert val[0]==w and min(bernstein(p,w,d).values())==val[1]>0
                return 1
            ds={p[len(path)][0] for p in cover if len(p)>len(path) and p[:len(path)]==path}
            assert len(ds)==1
            i=next(iter(ds))
            return sum(replay(path+((i,k),),v) for k,v in enumerate(boxes(w,i)))
        assert replay((),box)==len(leaves)
    return {"certified":ok,"cells_checked":checked,"positive_leaves":len(leaves),
        "root_bernstein":min(root.values())>0,"interval":interval(p,box)[0]>0,"degree":largest}

def test():
    p=parse("(&1 - x1) pow 2 + &1 / &4",1)
    assert p=={(0,):F(5,4),(1,):F(-2),(2,):F(1)}
    assert parse("-- x1 pow 2 + x1",1)=={(2,):F(1),(1,):F(1)}
    assert parse("-- (x1 pow 2) + x1",1)=={(2,):F(-1),(1,):F(1)}
    assert parse("&4 - &2 - &1 + &3",1)=={(0,):F(4)}
    assert parse("&2 * &3 / &4",1)=={(0,):F(3,2)}
    assert parse("&2 / &3 * x1",1)=={(1,):F(2,3)}
    d=(2,);box=((F(0),F(2)),)
    q=bernstein(p,box,d);l,r=halves(q,d,0)
    assert (l,r)==tuple(bernstein(p,b,d) for b in boxes(box,0))
    assert certify(p,box)["certified"]
    return 8

def audit(path):
    raw=path.read_bytes()
    actual=hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()
    if actual!=SOURCE_BLOB:raise ValueError("wrong source blob")
    text=raw.decode()
    # Ignore code comments; only the pinned, static bindings are extracted.
    text=re.sub(r"\(\*.*?\*\)","",text,flags=re.S)
    stats=collections.Counter();rows=[]
    for c in CASE:
        p,m,dom=grab(text,c,"poly"),grab(text,c,"min"),grab(text,c,"dom")
        left,right=map(domain,dom)
        if len(left)!=len(right) or not all(a<b for a,b in zip(left,right)):raise Reject("bad box")
        n=len(left);box=tuple(zip(left,right))
        polynomial=plus(parse(p,n),{(0,)*n:constant(m)},F(-1))
        try:result=certify(polynomial,box)
        except Reject as e:
            stats[str(e)]+=1;continue
        stats["assessed"]+=1
        stats["verified_box"]+=result["certified"]
        stats["interval_verified"]+=result["interval"]
        stats["root_bernstein_verified"]+=result["root_bernstein"]
        rows.append({"variables":n,"term_count":len(polynomial),**result})
    return {"git_blob":actual,"source_sha256":hashlib.sha256(raw).hexdigest(),"counts":stats,
        "anonymous_results":rows,"self_checks":test(),"fit_admitted":False}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    test();a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
