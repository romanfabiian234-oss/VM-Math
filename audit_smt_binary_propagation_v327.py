"""Exact disjunctive branch exclusion on attributed scheduling constraints."""
import argparse, collections, hashlib, heapq, json, re, subprocess, tarfile
from pathlib import Path
from fractions import Fraction as F
from audit_smt_rdl_v325 import SHA, ATTRIBUTION, Reject, compare, exact, forms, real_truth, replay_cycle, ZERO

def decode(text):
    src=re.search(r"\(set-info\s+:source\s+\|([^|]+)\|\)",text[:16000])
    if not src or ATTRIBUTION["scheduling"] not in src[1]:
        raise Reject("unattributed")
    tags=re.findall(r"(?:set-info\s+:license\s+|SPDX-License-Identifier:\s*)([^\n]*)",text,re.I)
    if tags and not all(re.search(r"CC[- ]BY[ -]?4\.0|creativecommons\.org/licenses/by/4\.0",x,re.I) for x in tags):
        raise Reject("license_uncertain")
    if re.search(r"all rights reserved|non[- ]commercial|no derivatives",src[1],re.I):
        raise Reject("license_uncertain")
    variables=set(); assertions=[]; label=None; logic=False; checked=False
    for f in forms(text):
        if not isinstance(f,list) or not f: raise Reject("syntax")
        cmd,*args=f
        if cmd=="exit" and not args and checked: continue
        if checked: raise Reject("multiple_queries")
        if cmd=="set-info" and len(args)==2:
            if args[0]==":status":
                if label is not None: raise Reject("syntax")
                label=args[1]
        elif cmd=="set-logic" and args==["QF_RDL"] and not logic:
            logic=True
        elif cmd=="declare-fun" and logic and len(args)==3 and args[1]==[] and args[2]=="Real" and isinstance(args[0],str) and args[0] not in variables:
            variables.add(args[0])
        elif cmd=="assert" and len(args)==1 and logic:
            assertions.append(args[0])
        elif cmd=="check-sat" and not args and logic:
            checked=True
        else: raise Reject("unsupported_command")
    if not checked or label not in ("sat","unsat"): raise Reject("missing_query")
    base=[];branches=[]; base_ast=[];branch_ast=[]
    def single(a):
        es=compare(a,variables)
        if len(es)!=1 or es[0][3]:
            raise Reject("strict_or_equality_scope")
        return es[0]
    while assertions:
        f=assertions.pop()
        if f=="true": continue
        if not isinstance(f,list): raise Reject("not_list")
        if f[0]=="and" and len(f)>1:
            assertions.extend(reversed(f[1:]))
        elif f[0]=="or" and len(f)==3:
            branches.append(tuple(single(a) for a in f[1:]))
            branch_ast.append(f[1:])
        else:
            base.append(single(f));base_ast.append(f)
    if not branches or len(base)>512 or len(branches)>512 or len(variables)>125:
        raise Reject("size_or_type")
    return variables,base,branches,base_ast,branch_ast,label

def shortest(start,adj):
    ds={start:F(0)};prev={};pq=[(F(0),start)]
    while pq:
        d,a=heapq.heappop(pq)
        if ds[a]!=d: continue
        for b,w,i in adj.get(a,()):
            v=d+w
            if b not in ds or v<ds[b]:
                ds[b]=v;prev[b]=(a,i);heapq.heappush(pq,(v,b))
    return ds,prev

def exclusions(rows,br,model):
    adj=collections.defaultdict(list)
    for i,(a,b,c,s) in enumerate(rows):
        assert not s and c+model[a]-model[b]>=0
        adj[a].append((b,c+model[a]-model[b],i))
    dists={}
    blocked={}
    for k,(a,b,c,s) in enumerate(br):
        assert not s
        if b not in dists:
            dists[b]=shortest(b,adj)
        dist,prev=dists[b]
        if a not in dist or dist[a]-model[b]+model[a]+c>=0:
            continue
        path=[];j=a
        for _ in range(len(model)):
            if j==b:break
            j,i=prev[j];path.append(i)
        assert j==b
        cycle=path[::-1]+[len(rows)]
        assert replay_cycle([*rows,br[k]],cycle)
        blocked[k]=cycle
    return blocked

def propagate(variables,base,branches,base_ast,branch_ast,rounds):
    data=collections.Counter();rows=list(base); todo=set(range(len(branches)))
    for r in range(rounds+1):
        result,model=exact(rows,variables)
        if result=="unsat":
            assert replay_cycle(rows,model)
            return "unsat",data
        if all(real_truth(x,model) for x in base_ast) and all(any(real_truth(x,model) for x in q) for q in branch_ast):
            return "sat",data
        if r==rounds: break
        group=sorted(todo); flat=[b for i in group for b in branches[i]]
        blocked=exclusions(rows,flat,model)
        fresh=[]
        for i,k in enumerate(group):
            flag=(2*i in blocked,2*i+1 in blocked)
            if all(flag):
                data["double_excluded"]+=1
                return "unsat",data
            if any(flag):
                j=0 if flag[1] else 1
                fresh.append(branches[k][j]);todo.remove(k)
                data["forced_branches"]+=1
                data["cycle_edges_total"]+=len(blocked[2*i+1-j])
        if not fresh: break
        # Every implication in this simultaneous step was independently checked
        # using only constraints in the preceding round.
        data["rounds_with_forcing"]+=1
        rows.extend(fresh)
    return "unresolved",data

def test():
    a,b="a","b"; v={a,b}; base=[(a,b,F(0),False)]
    opt=(b,a,F(-1),False)
    assert exclusions(base,[opt,(b,a,F(0),False)],{a:F(0),b:F(0)})=={0:[0,1]}
    x=lambda n:(["-",b,a],n)
    aa=[["<=",*x("0")]]
    bb=[[["<=",*x("-1")],[">=",*x("1")]]]
    es=[[compare(w,v)[0] for w in row] for row in bb]
    got,d=propagate(v,base,es,aa,bb,2)
    assert got=="sat" and d["forced_branches"]==1
    bad=[[["<",*x("0")],[">=",*x("1")]]]
    # Contradictory unit exclusions are checked against non-strict bounds.
    bad=[[["<=",*x("-1")],[">=",*x("1")]]]
    q=[(b,a,F(0),False),(a,b,F(0),False)]
    a0=[["<=",*x("0")],[">=",*x("0")]]
    assert propagate(v,q,[[compare(w,v)[0] for w in bad[0]]],a0,bad,2)[0]=="unsat"
    return 3

def audit(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA: raise ValueError("bad archive")
    cnt=collections.Counter();metrics=collections.defaultdict(collections.Counter)
    shapes=set()
    proc=subprocess.Popen(["zstd","-dc",str(path)],stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout,mode="r|") as ar:
            for i,f in enumerate(ar,1):
                if i>260: raise ValueError("entry cap")
                if not f.isfile() or not f.name.startswith("non-incremental/QF_RDL/scheduling/") or not f.name.endswith(".smt2"):
                    continue
                cnt["source_files"]+=1
                try:
                    if f.size>2*1024**2: raise Reject("byte_cap")
                    spec=decode(ar.extractfile(f).read().decode())
                except Reject as e:
                    cnt[str(e)]+=1;continue
                v,x,y,px,py,label=spec
                shape=(len(v),len(x),len(y))
                shapes.add(shape)
                cnt["admitted"]+=1
                cnt["source_"+label]+=1
                for rounds in (0,1,3):
                    result,res=propagate(v,x,y,px,py,rounds)
                    m=metrics[str(rounds)];m.update(res)
                    m[result]+=1
                    m["any_forcing"]+=res["forced_branches"]>0
                    if result in ("sat","unsat"):
                        m["label_match" if result==label else "label_mismatch"]+=1
        for _ in iter(lambda:proc.stdout.read(65536),b""): pass
        if proc.wait()!=0: raise ValueError("incomplete archive")
    finally:
        if proc.poll() is None:
            proc.kill();proc.wait()
    return {"source_sha256":SHA,"counts":cnt,"rounds":metrics,"coarse_size_shapes":len(shapes),
        "self_checks":test(),"fit_admitted":False}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args();assert a.threads==1
    test()
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
