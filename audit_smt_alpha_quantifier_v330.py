"""Extend closed linear quantifiers to legal authored binder names by alpha renaming."""
import argparse
from collections import Counter,defaultdict
import hashlib,json,re,subprocess,tarfile
from pathlib import Path
from audit_smt_rdl_v325 import Reject, forms,NUMBER
from audit_smt_affine_conjunction_v328 import META,LRA_SOURCES,proposition,solve

REV={"<":">=","<=":">",">":"<=",">=":"<"}
def pack(atoms,names):
    def fmt(a):
        return "("+" ".join(map(fmt,a))+")" if isinstance(a,(list,tuple)) else a
    namestr="".join(f"(declare-const {v} Real)" for v in names)
    body=fmt(["and",*atoms]) if len(atoms)>1 else fmt(atoms[0])
    text="(set-logic QF_LRA)(set-info :source |Author replay benchmark|)(set-info :status sat)"+namestr+"(assert "+body+")(check-sat)"
    return proposition(text,"internal","QF_LRA")

def qualify(text,family):
    src=re.search(r"\(set-info\s+:source\s+\|([^|]+)\|\)",text[:24000])
    if not src or family not in LRA_SOURCES or LRA_SOURCES[family] not in src[1] or re.search(r"all rights reserved|non[- ]commercial|no derivatives",src[1],re.I):
        raise Reject("source_unconfirmed")
    tags=re.findall(r"(?:set-info\s+:license\s+|SPDX-License-Identifier:\s*)([^\n]*)",text,re.I)
    if tags and not all(re.search(r"CC[- ]BY[ -]?4\.0|creativecommons\.org/licenses/by/4\.0",o,re.I) for o in tags):
        raise Reject("license_uncertain")
    roots=[];label=None;logic=False;checked=False
    for f in forms(text):
        if not isinstance(f,list) or not f:raise Reject("syntax")
        op,*a=f
        if op=="exit" and not a and checked:continue
        if checked:raise Reject("multiple_queries")
        if op=="set-info" and len(a)==2:
            if a[0]==":status":
                if label is not None:raise Reject("syntax")
                label=a[1]
        elif op=="set-logic" and a==["LRA"] and not logic:logic=True
        elif op=="assert" and len(a)==1 and logic:roots.append(a[0])
        elif op=="check-sat" and not a and logic:checked=True
        elif op in ("declare-fun","declare-const") and logic:
            # Global declarations never enter the closed local replay.
            # A reference to one fails as an unknown term in pack().
            if op=="declare-fun" and not (len(a)==3 and a[1]==[] and a[2]=="Real"):raise Reject("unsupported_declaration")
            if op=="declare-const" and not (len(a)==2 and a[1]=="Real"):raise Reject("unsupported_declaration")
        else:raise Reject("unsupported_command")
    if not checked or len(roots)!=1 or label not in ("sat","unsat"):raise Reject("not_single_labeled_root")
    x=roots[0];neg=False
    if isinstance(x,list) and len(x)==2 and x[0]=="not":x=x[1];neg=True
    if not isinstance(x,list) or len(x)!=3 or x[0] not in ("forall","exists"):raise Reject("not_single_quantifier")
    op,bind,body=x
    names=[]
    env={}
    binder=re.compile(r"(?:[A-Za-z_?][A-Za-z_0-9!?.-]*|\|[^\n|]{1,120}\|)")
    while True:
        if not isinstance(bind,list) or not bind or len(bind)+len(names)>8:
            raise Reject("binder_cap")
        for b in bind:
            if not isinstance(b,list) or len(b)!=2 or b[1]!="Real" or not isinstance(b[0],str) or not binder.fullmatch(b[0]):
                raise Reject("unsupported_binder")
            key=b[0][1:-1] if b[0].startswith("|") else b[0]
            if key in env or key in ("true","false","+","-","*","/","<","<=",">",">=","=","and","or","not","exists","forall","let") or NUMBER.fullmatch(key):
                raise Reject("shadow_or_reserved_binder")
            v=f"q{len(names)}";names.append(v);env[key]=v
        if not (isinstance(body,list) and len(body)==3 and body[0]==op):
            break
        _,bind,body=body
    def rename(e,term=False):
        if isinstance(e,str):
            key=e[1:-1] if e.startswith("|") and e.endswith("|") else e
            if key in env:
                return env[key]
            if NUMBER.fullmatch(e) and len(e)<=60:return e
            # Never leave an unbound source atom that can collide with q0, etc.
            raise Reject("free_or_unknown_symbol")
        if not isinstance(e,list) or not e or e[0] not in ((*REV,"=","and") if not term else ("+","-","*","/")):
            raise Reject("body_not_conjunction")
        head=e[0]
        return [head,*(rename(v,term or head!="and") for v in e[1:])]
    body=rename(body)
    todo=[body];atoms=[]
    while todo:
        e=todo.pop()
        if isinstance(e,list) and e and e[0]=="and" and len(e)>1:
            todo.extend(e[1:]);continue
        if not isinstance(e,list) or len(e)!=3 or e[0] not in (*REV,"="):raise Reject("body_not_conjunction")
        atoms.append(e)
    if not atoms or len(atoms)>35:raise Reject("body_cap")
    # Parse every atom against only bound names before interpreting its semantic polarity.
    p=pack(atoms,names)
    if op=="exists":
        res,_,evidence,_=solve(p)
        if res=="cap":return res,label,op,neg,len(atoms),0
        val=res=="sat"
    else:
        # forall(conjunction) holds iff no negated atom has a countermodel.
        # Negation of equality splits into its two strict order alternatives.
        evidence=0;val=True;unknown=False
        for t,a,b in atoms:
            for comp in ("<",">") if t=="=" else (REV[t],):
                res,_,ee,_=solve(pack([(comp,a,b)],names))
                evidence+=ee
                if res=="sat":val=False;break
                if res=="cap":unknown=True
            if not val:break
        if val and unknown:return "cap",label,op,neg,len(atoms),0
    return ("sat" if val!=neg else "unsat"),label,op,neg,len(atoms),evidence

def test():
    def go(form):
        x='(set-logic LRA)(set-info :source |Geoff Sutcliffe|)(set-info :status sat)(declare-const y Real)(assert '+form+')(check-sat)'
        return qualify(x,"tptp")[0]
    assert go("(exists ((x Real)) (and (> x (/ 1 3)) (< x (/ 1 2))))")=="sat"
    assert go("(not (exists ((x Real)) (and (> x 1) (<= x 1))))")=="sat"
    assert go("(forall ((x Real)) (and (= (+ x 1) (+ 1 x)) (>= (- x x) 0)))")=="sat"
    assert go("(forall ((x Real)) (= x 0))")=="unsat"
    assert go("(not (forall ((x Real)) (< (* 2 x) x)))")=="sat"
    try:go("(exists ((x Real)) (= x y))")
    except Reject:pass
    else:raise AssertionError("captured free variable")
    assert go("(exists ((?X Real)) (exists ((|Y:0| Real)) (< ?X |Y:0|)))")=="sat"
    assert go("(forall ((|X| Real)) (= X X))")=="sat"
    try:go("(exists ((x Real)) (= q0 x))")
    except Reject:return 9
    raise AssertionError("alpha-name captured a free source variable")

def audit(path):
    md5,sha=META["LRA"]
    raw=path.read_bytes()
    if hashlib.md5(raw).hexdigest()!=md5 or hashlib.sha256(raw).hexdigest()!=sha:raise ValueError("archive digest")
    fam=defaultdict(Counter);counts=Counter();shapes=set()
    p=subprocess.Popen(["zstd","-dc",str(path)],stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=p.stdout,mode="r|") as ar:
            for i,f in enumerate(ar,1):
                if i>2500:raise ValueError("entry cap")
                q=f.name.split("/")
                if not f.isfile() or len(q)<4 or q[:2]!=["non-incremental","LRA"] or not f.name.endswith(".smt2"):continue
                c=fam[q[2]];c["files"]+=1
                try:
                    if f.size>110000:raise Reject("byte_cap")
                    r,label,kind,neg,n,e=qualify(ar.extractfile(f).read().decode(),q[2])
                    c[r]+=1
                    if r!="cap":
                        c["label_match" if r==label else "label_mismatch"]+=1
                        c["verified_"+("not_" if neg else "")+kind]+=1
                        c["verified_multiclause"]+=n>=2
                        if n>=2:shapes.add((q[2],kind,neg,n,r))
                except (Reject,UnicodeDecodeError) as err:c[str(err) if isinstance(err,Reject) else "encoding"]+=1
        for _ in iter(lambda:p.stdout.read(65536),b""):pass
        if p.wait()!=0:raise ValueError("truncated source")
    finally:
        if p.poll() is None:p.kill();p.wait()
    for c in fam.values():counts.update(c)
    return {"source_sha256":sha,"counts":counts,"family_counts":fam,"multiclause_size_profiles":len(shapes),"self_checks":test(),"fit_admitted":False}

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--source",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    a.add_argument("--threads",type=int,required=True)
    p=a.parse_args();assert p.threads==1
    test();p.out.write_text(json.dumps(audit(p.source),indent=2,sort_keys=True)+"\n")
