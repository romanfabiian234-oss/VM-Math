"""Replay exact polynomial bound vs rational existential witness on paired PVS domains."""
import argparse,ast,hashlib,itertools,json,re
from fractions import Fraction as Q
from pathlib import Path
import audit_flyspeck_elementary_box_v336 as e

BLOB="70fb0fdec0ecd6cf3bf88ea08e321ea9b691a1cc"
NAMES=("crespo1","crespo2","crespo3")

def parse(s):
    t=s.strip().replace("^","**")
    def f(n):
        if isinstance(n,ast.Constant):
            x=ast.get_source_segment(t,n)
            if not x or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?",x):raise ValueError("not exact numeral")
            return Q(x)
        if isinstance(n,ast.Name) and n.id in ("x","y","z"):return n.id
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,ast.USub):return "--",f(n.operand)
        if isinstance(n,ast.BinOp):
            k={ast.Add:"+",ast.Sub:"-",ast.Mult:"*",ast.Div:"/",ast.Pow:"pow"}.get(type(n.op))
            if not k:raise ValueError("operator")
            a,b=f(n.left),f(n.right)
            if k=="pow":
                if not isinstance(b,Q) or b.denominator!=1 or not 0<=b<=8:raise ValueError("power")
                b=int(b)
            return k,a,b
        raise ValueError("not static polynomial")
    return f(ast.parse(t,mode="eval").body)

def exact(e,w):
    if isinstance(e,Q):return e
    if isinstance(e,str):return w[e]
    k,a,*b=e; x=exact(a,w)
    if k=="--":return -x
    if k=="pow":return x**b[0]
    y=exact(b[0],w)
    return {"+":lambda:x+y,"-":lambda:x-y,"*":lambda:x*y,"/":lambda:x/y}[k]()

def get(text,name):
    r=re.search(r"^\s*"+name+r"\s*:\s*LEMMA\s*(.*?)(?=^\s*%\|-)",text,re.M|re.S)
    if not r:raise ValueError("missing source root")
    s=r[1].strip()
    existential=s.startswith("EXISTS")
    if existential:
        g=re.match(r"EXISTS\s*\(([^)]+)\)\s*:\s*",s)
        if not g:raise ValueError("quantifier")
        var=set(x.strip() for x in g[1].split(","))
        s=s[g.end():];parts=s.split("AND");body=parts.pop()
    else:
        q=s.split("IMPLIES")
        if len(q)!=2:raise ValueError("not implication")
        parts=q[0].split("AND");body=q[1];var=None
    box={}
    for part in parts:
        h=re.fullmatch(r"\s*abs\(([xyz])\)\s*<=\s*([0-9]+(?:\.[0-9]+)?)\s*",part)
        if not h or h[1] in box:raise ValueError("not axis box")
        b=Q(h[2]);box[h[1]]=(-b,b)
    if not box or (existential and var!=set(box)):raise ValueError("binding")
    k=re.split(r"(<=|>=|<|>)",body)
    if len(k)!=3:raise ValueError("comparison")
    a,b=parse(k[0]),parse(k[2])
    if k[1].startswith(">"):a,b=b,a
    return existential,box,(a,b,len(k[1])==1)

def witness(goal,box):
    a,b,strict=goal
    levels=tuple(Q(i,4) for i in (0,4,2,1,3))
    axes=sorted(box)
    for i,choice in enumerate(itertools.product(levels,repeat=len(axes)),1):
        w={v:box[v][0]+f*(box[v][1]-box[v][0]) for v,f in zip(axes,choice)}
        d=exact(b,w)-exact(a,w)
        if d>0 or (not strict and d==0):
            assert all(lo<=w[v]<=hi for v,(lo,hi) in box.items())
            p={v:(x,x) for v,x in w.items()}
            aa,bb=e.interval(a,p),e.interval(b,p)
            assert aa==(exact(a,w),)*2 and bb==(exact(b,w),)*2
            return True,i
    return False,5**len(axes)

def audit(path):
    data=path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=BLOB:raise ValueError("source identity")
    s=data.decode();rows=[]
    for name in NAMES:
        u,small,target=get(s,name+"a_")
        ex,big,opp=get(s,name+"b_")
        assert not u and ex and set(small)==set(big) and all(big[v][0]<small[v][0] and small[v][1]<big[v][1] for v in small)
        expected=(target[1],target[0],not target[2])
        # Equal numeric ASTs, explicitly opposite target; do not claim a pair
        # for same-direction or changed-goal siblings.
        matched=expected==opp
        ca,cells=e.certify(target,small,255)
        ext,tries=witness(opp,big)
        inner,num=witness(opp,small) if matched else (False,0)
        if ca and matched: assert not inner
        rows.append(dict(exact_opposite=matched,universal_certificate=ca,universal_cells=cells,
            existential_rational_witness=ext,outer_witness_checks=tries,inner_witness_observed=inner,
            inner_checked_points=num,paired_verified=matched and ca and ext))
    return dict(git_blob=BLOB,source_sha256=hashlib.sha256(data).hexdigest(),source_pairs=len(rows),
        exact_opposite_pairs=sum(x["exact_opposite"] for x in rows),paired_verified=sum(x["paired_verified"] for x in rows),
        anonymous_results=rows,fit_admitted=False)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
