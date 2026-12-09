"""Read a pinned archive as inert expressions; independently check exact RDL evidence."""
import argparse
from collections import Counter
from fractions import Fraction as F
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

SHA = "c7270e875959b56a40959153e77e12e45c1c01abd9b282ff1d381f1dadb6c1b3"
ATTRIBUTION = {
    "SMT-Temporal-Planning-Benchmarks": "Maris and P.Regnier",
    "skdmxa": "Leonardo de Moura", "skdmxa2": "Kazuhiro Ogata",
    "scheduling": "Andre Henning", "check": "Organizers",
}
TOKEN = re.compile(r'\s+|;[^\n]*|[()]|\|[^|]*\||"(?:[^"]|"")*"|[^\s();"|]+')
NUMBER = re.compile(r"-?[0-9]+(?:\.[0-9]+)?\Z")
ZERO = ""

class Reject(ValueError):
    pass

def forms(text):
    stack = [[]]
    at = 0
    for i, t in enumerate(TOKEN.finditer(text)):
        if i >= 180000:
            raise Reject("token_cap")
        if t.start() != at:
            raise Reject("syntax")
        at = t.end()
        val = t[0]
        if val.isspace() or val.startswith(";"):
            continue
        if val == "(":
            if len(stack) >= 90:
                raise Reject("depth_cap")
            stack.append([])
        elif val == ")":
            if len(stack) == 1 or not stack[-1]:
                # Empty argument lists in declarations are legal.
                if len(stack) == 1:
                    raise Reject("syntax")
            q = stack.pop()
            stack[-1].append(q)
        else:
            stack[-1].append(val)
    if at != len(text) or len(stack) != 1:
        raise Reject("syntax")
    return stack[0]

def linear(expr, reals):
    if isinstance(expr, str):
        if expr in reals:
            return Counter({expr:1}), F(0)
        if len(expr) <= 100 and NUMBER.fullmatch(expr):
            return Counter(), F(expr)
        raise Reject("unsupported_term")
    op, *terms = expr
    if op not in ("+", "-", "/") or not terms:
        raise Reject("unsupported_term")
    items = [linear(t, reals) for t in terms]
    if op == "/":
        if len(items)!=2 or items[1][0] or items[0][0] or not items[1][1]:
            raise Reject("unsupported_term")
        return Counter(), items[0][1]/items[1][1]
    co, k = Counter(), F(0)
    for j,(p,s) in enumerate(items):
        sign = -1 if op == "-" and (j or len(items)==1) else 1
        for v,a in p.items():
            co[v] += sign*a
        k += sign*s
    return Counter({v:a for v,a in co.items() if a}), k

def compare(expr, reals):
    if not isinstance(expr,list) or len(expr)!=3 or expr[0] not in ("<","<=",">",">=","="):
        raise Reject("nonconjunctive_or_bool")
    op, a, b = expr
    # Preserve an independent syntactic evaluation route for witness checking.
    if op in (">",">="):
        a,b=b,a
    co,k=linear(["-",a,b],reals)
    def edge(terms, c):
        if len(terms)>2 or any(x not in (-1,1) for x in terms.values()) or len(set(terms.values()))!=len(terms):
            raise Reject("not_difference")
        x=next((v for v,k in terms.items() if k==1),ZERO)
        y=next((v for v,k in terms.items() if k==-1),ZERO)
        return y,x,c,op in ("<",">")
    e=edge(co,-k)
    return [e,edge({v:-n for v,n in co.items()},k)] if op=="=" else [e]

def value(expr, model):
    if isinstance(expr,str):
        return model[expr] if expr in model else F(expr)
    op,*rest=expr
    vs=[value(x,model) for x in rest]
    if op=="+": return sum(vs,F(0))
    if op=="-": return vs[0]-sum(vs[1:]) if len(vs)>1 else -vs[0]
    if op=="/": return vs[0]/vs[1]
    raise AssertionError("accepted unsupported arithmetic")

def real_truth(expr, model):
    op,x,y=expr
    a,b=value(x,model),value(y,model)
    return {"<":a<b,"<=":a<=b,">":a>b,">=":a>=b,"=":a==b}[op]

def replay_cycle(edges, seq):
    if not seq or len(set(seq))!=len(seq):
        return False
    trace=[edges[i] for i in seq]
    if not all(trace[i-1][1]==e[0] for i,e in enumerate(trace)):
        return False
    total=sum(e[2] for e in trace)
    return total < 0 or (total==0 and any(e[3] for e in trace))

def exact(edges, variables):
    pred={}
    ds={v:(F(0),0) for v in variables|{ZERO}}
    for _ in ds:
        changed=None
        for i,(a,b,c,s) in enumerate(edges):
            v=(ds[a][0]+c,ds[a][1]-int(s))
            if v<ds[b]:
                pred[b]=i
                ds[b]=v
                changed=b
        if changed is None:
            break
    else:
        if changed is None:
            raise AssertionError("iteration")
        for _ in ds:
            changed=edges[pred[changed]][0]
        st=changed
        path=[]
        while True:
            i=pred[changed]
            path.append(i)
            changed=edges[i][0]
            if changed==st:
                break
            if len(path)>len(ds):
                raise AssertionError("predecessor cap")
        rev=path[::-1]
        if not replay_cycle(edges,rev):
            raise AssertionError("invalid cycle")
        return "unsat",rev
    bounds=[F(1)]
    for a,b,c,s in edges:
        from_q,from_i=ds[a]
        to_q,to_i=ds[b]
        slack=from_q+c-to_q
        coeff=to_i-from_i
        if slack>0 and coeff>0:
            bounds.append(slack/(2*coeff))
    eps=min(bounds)
    base=ds[ZERO][0]+eps*ds[ZERO][1]
    model={v:q+eps*i-base for v,(q,i) in ds.items()}
    for a,b,c,s in edges:
        assert model[b]-model[a] < c if s else model[b]-model[a] <= c
    return "sat",model

def root(text,fam):
    # Headers may contain comments and multi-line source strings.
    # Scope: official release license; conflicting or uncertain overrides rejected.
    prefix=text[:16000]
    source=re.search(r"\(set-info\s+:source\s+\|([^|]*)\|\)",prefix)
    if fam not in ATTRIBUTION or not source or ATTRIBUTION[fam] not in source[1]:
        raise Reject("source_unknown")
    overrides=re.findall(r"(?:set-info\s+:license\s+|SPDX-License-Identifier:\s*)([^\n]*)",text,re.I)
    if overrides and not all(re.search(r"CC[- ]BY[ -]?4\.0|creativecommons\.org/licenses/by/4\.0",o,re.I) for o in overrides):
        raise Reject("license_uncertain")
    if re.search(r"all rights reserved|non[- ]commercial|no derivatives",source[1],re.I):
        raise Reject("license_uncertain")
    logic=False
    checked=False
    vars=set()
    declared=set()
    exprs=[]
    label=None
    for f in forms(text):
        if not isinstance(f,list) or not f or not isinstance(f[0],str):
            raise Reject("syntax")
        cmd,*args=f
        if cmd=="exit" and not args and checked:
            continue
        if cmd=="set-info" and len(args)==2 and not checked:
            if args[0]==":status":
                if label is not None: raise Reject("syntax")
                label=args[1]
            continue
        if cmd=="set-logic" and args==["QF_RDL"] and not logic and not checked:
            logic=True
        elif cmd in ("declare-const","declare-fun") and logic and not checked:
            if cmd=="declare-const" and len(args)==2:
                n,sort=args
            elif cmd=="declare-fun" and len(args)==3 and args[1]==[]:
                n,_,sort=args
            else:
                raise Reject("unsupported_command")
            if not isinstance(n,str) or not n or n in declared or sort not in ("Real","Bool") or NUMBER.fullmatch(n):
                raise Reject("unsupported_command")
            declared.add(n)
            if sort=="Real": vars.add(n)
        elif cmd=="assert" and len(args)==1 and not checked:
            exprs.append(args[0])
        elif cmd=="check-sat" and not args and not checked:
            checked=True
        else:
            raise Reject("unsupported_command")
    if not checked or not exprs or label not in ("sat","unsat"):
        raise Reject("missing_status_or_assertions")
    pending=list(reversed(exprs)); atoms=[]
    while pending:
        e=pending.pop()
        if isinstance(e,list) and e and e[0]=="and" and len(e)>1:
            pending.extend(reversed(e[1:]))
        else:
            atoms.append(e)
    if len(vars)>350 or len(atoms)>2400:
        raise Reject("core_cap")
    es=[o for a in atoms for o in compare(a,vars)]
    result,data=exact(es,vars)
    if result=="sat":
        assert all(real_truth(a,data) for a in atoms)
    return result,label,len(vars),len(es),len(data)

def self_checks():
    # Positive slack supports strict constraints; zero or negative cycles do not.
    a,b="a","b"; v={a,b}
    for e,expected in [
        ([(a,b,F(0),True),(b,a,F(1),False)],"sat"),
        ([(a,b,F(0),True),(b,a,F(0),False)],"unsat"),
        ([(a,b,F(0),False),(b,a,F(0),False)],"sat"),
        ([(a,b,F(0),False),(b,a,F(-1,10**31),False)],"unsat"),
        ([(ZERO,ZERO,F(0),True)],"unsat"),
        ([(ZERO,b,F(1,3),True),(b,ZERO,F(-1,4),True)],"sat")]:
        assert exact(e,v)[0]==expected
    assert not replay_cycle([(a,b,F(-1),False)],[0])
    return 7

def audit(path):
    with path.open("rb") as f:
        d=hashlib.file_digest(f,"sha256").hexdigest()
    if d!=SHA or path.stat().st_size!=10005034:
        raise ValueError("archive identity mismatch")
    out={"source_sha256":d,"self_checks":self_checks(),"families":{},"fit_admitted":False}
    counts=Counter()
    proc=subprocess.Popen(["zstd","-dc",str(path)],stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as t:
            for i,f in enumerate(t,1):
                if i>260: raise ValueError("archive entry cap")
                chunks=f.name.split("/")
                if not f.isfile() or len(chunks)!=4 or chunks[:2]!=["non-incremental","QF_RDL"] or not f.name.endswith(".smt2"):
                    continue
                fam=chunks[2]
                c=out["families"].setdefault(fam,Counter())
                c["files"]+=1
                try:
                    if fam not in ATTRIBUTION: raise Reject("source_unknown")
                    if f.size>2*1024**2: raise Reject("byte_cap")
                    r,label,nv,nedge,evidence=root(t.extractfile(f).read().decode("utf8"),fam)
                    c["verified_"+r]+=1
                    c["label_match" if r==label else "label_mismatch"]+=1
                    c["max_vars"]=max(nv,c["max_vars"])
                    c["max_edges"]=max(nedge,c["max_edges"])
                    c["max_evidence_size"]=max(evidence,c["max_evidence_size"])
                except Reject as e:
                    c[str(e)]+=1
        # Consume trailing padding before collecting zstd's result.
        for _ in iter(lambda:proc.stdout.read(65536),b""):
            pass
        if proc.wait()!=0: raise ValueError("incomplete zstd stream")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    for c in out["families"].values():
        counts.update({k:v for k,v in c.items() if not k.startswith("max_")})
    out["counts"]=counts
    return out

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    assert a.threads==1
    o=audit(a.source)
    a.out.write_text(json.dumps(o,sort_keys=True,indent=2)+"\n")
