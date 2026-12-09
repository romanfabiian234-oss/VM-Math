"""Qualify a bounded RDL Boolean extension without interpreting unknown SMT code."""
import argparse, collections, hashlib, json, re, tarfile, subprocess
from pathlib import Path
from audit_smt_rdl_v325 import SHA, ATTRIBUTION, forms, Reject, compare

FAMILY_TAGS = {"check","scheduling","SMT-Temporal-Planning-Benchmarks","skdmxa","skdmxa2"}

def qual(text,family):
    source=re.search(r"\(set-info\s+:source\s+\|([^|]+)\|\)",text[:12000])
    if not source or ATTRIBUTION[family] not in source[1]:
        return "source_unknown",0,0
    tags=re.findall(r"(?:set-info\s+:license\s+|SPDX-License-Identifier:\s*)([^\n]*)",text,re.I)
    if tags and not all(re.search(r"CC[- ]BY[ -]?4\.0|creativecommons\.org/licenses/by/4\.0",t,re.I) for t in tags):
        return "license_uncertain",0,0
    if re.search(r"all rights reserved|non[- ]commercial|no derivatives",source[1],re.I):
        return "license_uncertain",0,0
    label=None
    bools=set()
    reals=set()
    todo=[]
    for f in forms(text):
        if not isinstance(f,list) or not f:
            raise Reject("syntax")
        op,*args=f
        if op=="set-info" and args[0]==":status": label=args[1]
        elif op=="declare-fun" and len(args)==3 and args[1]==[]:
            n,_,sort=args
            if sort=="Bool": bools.add(n)
            elif sort=="Real": reals.add(n)
            else: raise Reject("unsupported_sort")
        elif op=="declare-const" and len(args)==2:
            n,sort=args
            if sort=="Bool": bools.add(n)
            elif sort=="Real": reals.add(n)
            else: raise Reject("unsupported_sort")
        elif op=="assert" and len(args)==1:
            todo.append(args[0])
        elif op not in ("set-info","set-logic","check-sat","exit"):
            raise Reject("unsupported_command")
    if label not in ("sat","unsat") or not todo:
        raise Reject("missing_status_or_assertions")
    guards=set()
    disj=0
    count=0
    while todo:
        e=todo.pop()
        count+=1
        if isinstance(e,str):
            if e in bools: guards.add(e)
            elif e not in ("true","false"): return "unbound_atom",len(guards),disj
            continue
        op,*args=e
        if op in ("and","or","not","=>","xor","ite"):
            if op in ("or","xor","ite","=>"):
                disj+=1
            todo.extend(args)
            continue
        if op=="=" and len(args)==2 and all(isinstance(x,str) and x in bools|{"true","false"} for x in args):
            todo.extend(args)
            continue
        try:
            compare(e,reals)
        except Reject as err:
            return "unknown_predicate_or_term_"+str(err),len(guards),disj
    if not guards and not disj: return "pure_only",0,0
    if len(guards)>8 or disj>12 or count>1500 or len(reals)>100:
        return "over_guard_budget",len(guards),disj
    return "guard_candidate_"+label,len(guards),disj

def audit(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA: raise ValueError("bad archive")
    families={}
    proc=subprocess.Popen(["zstd","-dc",str(path)],stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as ar:
            for i,f in enumerate(ar,1):
                if i>260: raise ValueError("entry cap")
                chunks=f.name.split("/")
                if not f.isfile() or len(chunks)!=4 or chunks[:2]!=["non-incremental","QF_RDL"] or not f.name.endswith(".smt2"):
                    continue
                family=chunks[2]; c=families.setdefault(family,collections.Counter())
                try:
                    if family not in FAMILY_TAGS: raise Reject("source_unknown")
                    if f.size>2*1024**2: raise Reject("byte_cap")
                    state,g,d=qual(ar.extractfile(f).read().decode(),family)
                    c[state]+=1
                    c["max_bool_seen"]=max(g,c["max_bool_seen"])
                    c["max_branch_ops_seen"]=max(d,c["max_branch_ops_seen"])
                except Reject as e:
                    c[str(e)]+=1
        for _ in iter(lambda:proc.stdout.read(65536),b""): pass
        if proc.wait()!=0: raise ValueError("incomplete archive")
    finally:
        if proc.poll() is None:
            proc.kill();proc.wait()
    total=collections.Counter()
    for c in families.values(): total.update({k:v for k,v in c.items() if not k.startswith("max_")})
    return {"source_sha256":SHA,"counts":total,"families":families,"fit_admitted":False,
        "guard_fit_scope": all(total["guard_candidate_"+label]>=10 for label in ("sat","unsat")) and
        sum(any(k.startswith("guard_candidate_") for k in c) for c in families.values())>=2}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,default=1)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
