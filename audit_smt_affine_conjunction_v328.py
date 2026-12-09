"""Bounded exact linear-arithmetic proof and model audit of official inert SMT."""
import argparse, collections, hashlib, json, math, re, subprocess, tarfile
from pathlib import Path
from fractions import Fraction as F
from audit_smt_rdl_v325 import Reject, forms, NUMBER
from audit_metamath_affine_cone_v316 import cert
from audit_metamath_affine_witness_v319 import witness

META={
    "LRA":("44ac20ef5f179fc2610188c73b2f8bb8","89f73c32150ccc1fdbda3dcb459e4c687a75bea2a96cb53a6d5f7f9c55c67bae"),
    "QF_LRA":("20d2d2e032fa8f7c9ea741e08f59ece1",None),
}
LRA_SOURCES={"scholl-smt08":"Scholl, Christoph","2010-Monniaux-QE":"Monniaux, David",
             "keymaera":"Submitted by Dejan Jovanovic","tptp":"Geoff Sutcliffe",
             "20230331-polyv":"David Avis, Charles Jordan"}
AGREE={"<":lambda x,y:x<y,"<=":lambda x,y:x<=y,">":lambda x,y:x>y,
       ">=":lambda x,y:x>=y,"=":lambda x,y:x==y}

def add(a,b):
    c=dict(a)
    for k,v in b.items():c[k]=c.get(k,F(0))+v
    return {k:v for k,v in c.items() if v}
def mul(a,s):
    return {k:v*s for k,v in a.items() if v*s}
def encode(e,vars):
    if isinstance(e,str):
        if e in vars:return {e:F(1)}
        if len(e)<=60 and NUMBER.fullmatch(e):return {None:F(e)}
        raise Reject("unknown_term")
    if not e: raise Reject("bad_term")
    op,*args=e
    if not args or op not in ("+","-","*","/"):raise Reject("unknown_term")
    x=[encode(a,vars) for a in args]
    if op in ("+","-"):
        if op=="-" and len(x)==1: return mul(x[0],F(-1))
        out=x[0]
        for v in x[1:]:out=add(out,mul(v,F(-1) if op=="-" else F(1)))
        return out
    if op=="/" and (len(x)!=2 or set(x[1])!={None} or not x[1][None]):
        raise Reject("nonconstant_division")
    if op=="/":return mul(x[0],1/x[1][None])
    if sum(any(k is not None for k in v) for v in x)>1:
        raise Reject("nonlinear")
    scale=math.prod(v.get(None,F(0)) for v in x if not any(k is not None for k in v))
    var=[v for v in x if any(k is not None for k in v)]
    return mul(var[0],scale) if var else {None:scale}

def scalar(e,w):
    if isinstance(e,str):return w[e] if e in w else F(e)
    op,*args=e
    x=[scalar(a,w) for a in args]
    if op=="+":return sum(x,F(0))
    if op=="-":return x[0]-sum(x[1:],F(0)) if len(x)>1 else -x[0]
    if op=="*":return math.prod(x)
    if op=="/":return x[0]/x[1]
    raise AssertionError("unchecked term")

def proposition(spec,fam,logic):
    src=re.search(r"\(set-info\s+:source\s+\|([^|]+)\|\)",spec[:24000])
    if not src or not src[1].strip() or re.search(r"source unknown|unknown source|all rights reserved|non[- ]commercial|no derivatives",src[1],re.I):
        raise Reject("source_unconfirmed")
    if logic=="LRA" and (fam not in LRA_SOURCES or LRA_SOURCES[fam] not in src[1]):
        raise Reject("source_unconfirmed")
    if logic=="QF_LRA" and not re.search(r"submitted|author|benchmark|generated|paper|university|@|http",src[1],re.I):
        raise Reject("source_unconfirmed")
    tags=re.findall(r"(?:set-info\s+:license\s+|SPDX-License-Identifier:\s*)([^\n]*)",spec,re.I)
    if tags and not all(re.search(r"CC[- ]BY[ -]?4\.0|creativecommons\.org/licenses/by/4\.0",o,re.I) for o in tags):
        raise Reject("license_uncertain")
    var=set();todo=[];label=None;seen_logic=False;checked=False
    for node in forms(spec):
        if not isinstance(node,list) or not node:raise Reject("syntax")
        op,*args=node
        if op=="exit" and not args and checked:continue
        if checked:raise Reject("multiple_queries")
        if op=="set-info" and len(args)==2:
            if args[0]==":status":
                if label is not None:raise Reject("syntax")
                label=args[1]
        elif op=="set-logic" and args==[logic] and not seen_logic:
            seen_logic=True
        elif op in ("declare-fun","declare-const") and seen_logic:
            if op=="declare-fun" and len(args)==3 and args[1]==[]:name,_,typ=args
            elif op=="declare-const" and len(args)==2:name,typ=args
            else:raise Reject("unsupported_declaration")
            if typ!="Real" or not isinstance(name,str) or name in var or NUMBER.fullmatch(name):
                raise Reject("unsupported_declaration")
            var.add(name)
        elif op=="assert" and len(args)==1 and seen_logic:todo.append(args[0])
        elif op=="check-sat" and not args and seen_logic:checked=True
        else:raise Reject("unsupported_command")
    if not checked or not todo or label not in ("sat","unsat"):raise Reject("missing_metadata")
    if len(var)>8:raise Reject("variable_cap")
    atoms=[]
    while todo:
        a=todo.pop()
        if a=="true":continue
        if a=="false":atoms.append(("=","0","1"));continue
        if isinstance(a,list) and a and a[0]=="and" and len(a)>1:todo.extend(a[1:]);continue
        if isinstance(a,list) and a and a[0] in ("forall","exists"):raise Reject("quantified")
        if not isinstance(a,list) or len(a)!=3 or a[0] not in AGREE:raise Reject("nonconjunctive")
        atoms.append(a)
    if not atoms or len(atoms)>45:raise Reject("predicate_cap")
    v=tuple(sorted(var));rows=[]
    for op,a,b in atoms:
        l,r=encode(a,var),encode(b,var)
        q=add(r,mul(l,F(-1))) if op in ("<","<=") else add(l,mul(r,F(-1)))
        z=tuple(q.get(x,F(0)) for x in (*v,None))
        L=math.lcm(*(x.denominator for x in z))
        t=tuple(int(x*L) for x in z)
        if any(abs(i).bit_length()>110 for i in t):raise Reject("coefficient_cap")
        rows.append((t,op in ("<",">")))
        if op=="=":rows.append((tuple(-i for i in t),False))
    return label,atoms,v,rows

def solve(p):
    label,atoms,v,rows=p
    status,w,steps=cert(rows,cap=160,pairs_cap=1800)
    if status=="certified":
        weights=w["weights"]
        assert weights and all(k>0 and 0<=i<len(rows) for i,k in weights.items())
        sums=[sum(wt*rows[i][0][j] for i,wt in weights.items()) for j in range(len(v)+1)]
        strict=any(rows[i][1] for i in weights)
        assert not any(sums[:-1]) and (sums[-1]<0 or sums[-1]==0 and strict)
        return "unsat",label,len(weights),steps
    if status=="cap": return "cap",label,0,steps
    stat,vals=witness(rows)
    if stat=="cap":return "cap",label,0,steps
    assert stat=="witness"
    env=dict(zip(v,vals))
    assert all(AGREE[op](scalar(a,env),scalar(b,env)) for op,a,b in atoms)
    return "sat",label,len(env),steps

def test():
    prefix='(set-logic QF_LRA)(set-info :source |Author math benchmark|)(set-info :status unsat)(declare-fun x () Real)(declare-const y Real)'
    q='(assert (and (>= (+ (* 2 x) y) 1) (>= y 0) (<= (+ (* 2 x) (* 3 y)) 0)))(check-sat)'
    a=solve(proposition(prefix+q,"test","QF_LRA"))
    assert a[0]=="unsat" and a[2]==3
    r=prefix.replace(":status unsat",":status sat")
    q='(assert (and (> x (/ 1 3)) (< x (/ 1 2)) (= y (* 2 x))))(check-sat)'
    assert solve(proposition(r+q,"test","QF_LRA"))[:2]==("sat","sat")
    for e in ('(or (> x 0) (< x 0))','(exists ((z Real)) (= z x))','(>= (* x y) 1)'):
        try:proposition(r+'(assert '+e+')(check-sat)',"test","QF_LRA")
        except Reject:continue
        raise AssertionError("wrong admission")
    return 5

def scan(path,logic):
    md5,sha=META[logic]
    with path.open("rb") as f:
        if hashlib.file_digest(f,"md5").hexdigest()!=md5:raise ValueError("bad md5")
    with path.open("rb") as f:
        d=hashlib.file_digest(f,"sha256").hexdigest()
        if sha and d!=sha:raise ValueError("bad sha")
    totals=collections.Counter()
    fams=collections.defaultdict(collections.Counter)
    seen=collections.Counter();shapes=set()
    budget=1500; byte_budget=1024**3
    p=subprocess.Popen(["zstd","-dc",str(path)],stdout=subprocess.PIPE)
    partial=None
    try:
        with tarfile.open(fileobj=p.stdout,mode="r|") as rr:
            for i,f in enumerate(rr,1):
                byte_budget-=f.size
                if i>30000 or byte_budget<0:
                    partial="stream_cap";break
                q=f.name.split("/")
                if not f.isfile() or len(q)<4 or q[:2]!=["non-incremental",logic] or not f.name.endswith(".smt2"):
                    continue
                fam=q[2];seen[fam]+=1
                if f.size>110000 or seen[fam]>180:continue
                if budget==0:
                    partial="sample_cap";break
                budget-=1
                c=fams[fam];c["sampled"]+=1
                try:
                    prop=proposition(rr.extractfile(f).read().decode(),fam,logic)
                    result,label,evi,steps=solve(prop)
                except (Reject, UnicodeDecodeError) as e:
                    c[str(e) if isinstance(e,Reject) else "encoding"]+=1;continue
                c[result]+=1
                if result!="cap":
                    c["label_match" if result==label else "label_mismatch"]+=1
                    c["proof_support_ge3"]+=result=="unsat" and evi>=3
                    if result=="unsat" and evi>=3:
                        shapes.add((fam,len(prop[2]),len(prop[3]),evi))
        if not partial:
            for _ in iter(lambda:p.stdout.read(65536),b""):pass
            if p.wait()!=0:raise ValueError("incomplete zstd stream")
    finally:
        if p.poll() is None:
            p.kill();p.wait()
    for c in fams.values():totals.update(c)
    return {"source_sha256":d,"logic":logic,"counts":totals,"family_counts":fams,
       "stream_seen":seen,"scan_stop":partial,"distinct_proof_size_profiles":len(shapes),"fit_admitted":False,
       "self_checks":test()}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--source",type=Path,required=True)
    p.add_argument("--logic",choices=META,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True);a=p.parse_args();assert a.threads==1
    test();a.out.write_text(json.dumps(scan(a.source,a.logic),indent=2,sort_keys=True)+"\n")
