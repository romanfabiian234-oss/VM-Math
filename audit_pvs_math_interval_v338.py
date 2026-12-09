"""Conservative independently replayed PVS interval examples, only seven math lemmas."""
import argparse,ast,hashlib,json,re
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import audit_flyspeck_elementary_box_v336 as elementary
from audit_flyspeck_atan_centered_v337 import binop,gap

SHA="ac831fbca39c93c4a7c42c57abe397e65dcbc81a"
NUM=re.compile(r"(?<![\w.])(?:[0-9]+(?:\.[0-9]+)?)(?![\w.])")

def syntax(src,eps):
    src=src.strip().replace("^","**")
    tree=ast.parse(src,mode="eval").body
    def encode(n):
        if isinstance(n,ast.Constant):
            literal=ast.get_source_segment(src,n)
            if literal is None or not NUM.fullmatch(literal):raise ValueError("numeric syntax")
            return Q(literal)
        if isinstance(n,ast.Name) and n.id in ("x","epsilon"):return eps if n.id=="epsilon" else "x"
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return "--",encode(n.operand)
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in ("abs","sq","ln","exp") and len(n.args)==1 and not n.keywords:
            name=n.func.id;arg=encode(n.args[0])
            if name=="sq":return "pow",arg,2
            return ("log" if name=="ln" else name),arg
        if isinstance(n,ast.BinOp):
            k={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Div:"/",ast.Pow:"pow"}.get(type(n.op))
            if not k:raise ValueError("unknown operator")
            x,y=encode(n.left),encode(n.right)
            if k=="pow":
                if not isinstance(y,Q) or not 0<=y<=12 or y.denominator!=1:raise ValueError("power exponent")
                return k,x,int(y)
            return k,x,y
        raise ValueError("unsupported PVS arithmetic")
    return encode(tree)

def get_roots(text):
    # Only the separately credited mathematical group, not other applications
    # and not the overlapping atan approximation example.
    ix=text.index("% The following problems were suggested by Behzad Akbarpour")
    end=text.index("%% The following examples are taken from",ix)
    s="\n".join(a.split("%",1)[0] for a in text[ix:end].splitlines())
    eps=re.search(r"\bepsilon\s*:\s*real\s*=\s*([0-9.]+)",s)
    if not eps:raise ValueError("missing literal epsilon")
    eps=Q(eps[1])
    roots=[]
    pat=r"ex([1-7])_ba\s*:\s*LEMMA\s*x\s*##\s*\[\|\s*([^,]+),\s*([^|]+)\|\]\s*IMPLIES\s*([\s\S]+?)(?=\bex[1-7]_ba\s*:|\Z)"
    for m in re.finditer(pat,s):
        def endpoint(t):
            v=elementary.interval(syntax(t,eps),{})
            if v[0]!=v[1]:raise ValueError("endpoint not rational")
            return v[0]
        a,b=endpoint(m[2]),endpoint(m[3])
        r=m[4].split("<=")
        if len(r)!=2 or not a<b:raise ValueError("comparison")
        roots.append((int(m[1]),(a,b),(syntax(r[0],eps),syntax(r[1],eps),False)))
    if [i for i,_,_ in roots]!=list(range(1,8)):raise ValueError("incomplete source group")
    return roots

def derivative(e):
    b=binop
    if isinstance(e,Q):return Q(0)
    if e=="x":return Q(1)
    k,x,*ys=e; a=derivative(x)
    if k=="--":return b("*",Q(-1),a)
    if k=="exp":return b("*",e,a)
    if k=="log":return b("/",a,x)
    if k=="pow":
        n=ys[0]
        return Q(0) if n==0 else b("*",b("*",Q(n),("pow",x,n-1)),a)
    if k=="abs":raise ValueError("split absolute values first")
    y=ys[0];c=derivative(y)
    if k in ("+","-"):return b(k,a,c)
    if k=="*":return b("+",b("*",a,y),b("*",x,c))
    if k=="/":return b("/",b("-",b("*",a,y),b("*",x,c)),("pow",y,2))
    raise ValueError("derivative unknown")

def reduce_abs(e):
    # Accepted goals' only abs occurs under subtraction by the fixed epsilon
    # on the LHS. Move that fixed term back before splitting into two bounds.
    a,b,s=e
    if isinstance(a,tuple) and a[0]=="-" and isinstance(a[1],tuple) and a[1][0]=="abs" and isinstance(a[2],Q):
        return gap((a[1],binop("+",b,a[2]),s))
    return gap(e)

def prove(expr,domain,mode,cap=63):
    def assess(x):
        plain=elementary.interval(expr,{"x":x})[0]
        if mode=="direct":return plain
        mid=sum(x)/2
        sl=elementary.interval(d,{"x":x})
        z=elementary.interval(expr,{"x":(mid,mid)})[0]
        return max(plain,z+elementary.mul(sl,(x[0]-mid,x[1]-mid))[0])
    d=derivative(expr) if mode=="centered" else None
    stack=[((),domain)];proof={};work=0
    while stack and work<cap:
        p,x=stack.pop();work+=1
        a=assess(x)
        if a>=0:proof[p]=(x,a);continue
        if len(p)>=14:return False,work
        m=sum(x)/2
        stack.extend(((p+(1,),(m,x[1])),(p+(0,),(x[0],m))))
    if stack:return False,work
    def check(p,x):
        if p in proof:
            z=assess(x);assert proof[p]==(x,z) and z>=0
            return 1
        m=sum(x)/2
        return check(p+(0,),(x[0],m))+check(p+(1,),(m,x[1]))
    assert check((),domain)==len(proof)
    return True,work
def audit(path):
    data=path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=SHA:raise ValueError("source identity")
    source=get_roots(data.decode())
    cnt=Counter();rows=[]
    for _,box,g in source:
        gs,s=reduce_abs(g)
        assert not s
        row={}
        for mode in ("direct","centered"):
            out=[prove(x,box,mode) for x in gs]
            checked=all(x for x,w in out);workers=sum(w for x,w in out)
            cnt[mode+"_roots_verified"]+=checked;cnt[mode+"_cells_checked"]+=workers
            row[mode]={"verified":checked,"cells":workers}
        rows.append(row)
    assert syntax("1.1 + sq(x)",Q(0))==("+",Q(11,10),("pow","x",2))
    return dict(git_blob=SHA,source_sha256=hashlib.sha256(data).hexdigest(),author_group_count=1,
       source_roots=len(source),counts=cnt,anonymous_results=rows,fit_admitted=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
