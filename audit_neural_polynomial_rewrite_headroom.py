"""Offline certified rewrite search for bounded polynomial lowering headroom."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from certified_learned_syntax import build
from expression_eval import Unsupported,parse
from vm_math_affine_neural_expression import normal_form,parser_for


OPS=("+","-","*")
LIT=lambda n:("n",n)
ZERO,ONE=LIT("0"),LIT("1")
RULES=("cancel","erase","sum_cancel","factor","associate","distribute")
MODES=("greedy","shortest","beam16")
MAX_NODES=160


def source(text,syntax):
    if not isinstance(text,str) or text.count("=")>1:
        raise ValueError("equation_scope")
    result=[]
    for side in text.split("="):
        raw=normal_form(side,variable=True)
        code=build(raw,*syntax,max_len=110)
        if code!=parse(raw):
            raise ValueError("independent_ast_mismatch")
        stack=[]
        for tag,v in code:
            if tag=="number":
                stack.append(LIT(v))
            elif tag=="binary" and v in OPS and len(stack)>=2:
                right,left=stack.pop(),stack.pop()
                stack.append((v,left,right))
            else:
                raise ValueError("outside_polynomial_rewrite_scope")
        if len(stack)!=1:
            raise ValueError("not_one_source_tree")
        result.append(stack[0])
    return result[0] if len(result)==1 else ("-",*result)


@lru_cache(maxsize=30000)
def facts(t):
    if t[0]=="n":
        d=int(t[1]=="31")
        return d,d,0,1
    a,b=facts(t[1]),facts(t[2])
    d=a[0]+b[0] if t[0]=="*" else max(a[0],b[0])
    return d,max(a[1],b[1],d),a[2]+b[2]+max(0,d-2),a[3]+b[3]+1


@lru_cache(maxsize=20000)
def ac(t):
    op=t[0]
    if op=="n":
        return t
    a,b=ac(t[1]),ac(t[2])
    if op=="-":
        return op,a,b
    items=[]
    for v in (a,b):
        items.extend(v[1:] if v[0]==op else (v,))
    # '+' and '*' are associative/commutative in this pure grammar only.
    return op,*sorted(items,key=repr)


def locate(t,path):
    for v in path:
        if v not in (0,1) or t[0]=="n":
            raise ValueError("bad proof path")
        t=t[v+1]
    return t


def replace(t,path,s):
    if not path:return s
    i,*rest=path
    return (t[0],replace(t[1],rest,s),t[2]) if i==0 else (t[0],t[1],replace(t[2],rest,s))


def local(t,rule,i,j):
    """Re-derive a local identity from the source node and explicit witnesses."""
    if t[0]=="n":
        raise ValueError("rewrite leaf")
    op,a,b=t
    if rule=="cancel" and (i,j)==(0,0) and op=="-" and ac(a)==ac(b):
        return ZERO
    if rule=="erase" and j==0:
        if i==0 and op in ("+","-") and b==ZERO:return a
        if i==1 and op=="+" and a==ZERO:return b
        if i==2 and op=="*" and (a==ZERO or b==ZERO):return ZERO
        if i==3 and op=="*" and a==ONE:return b
        if i==4 and op=="*" and b==ONE:return a
    if rule=="sum_cancel" and op=="-" and a[0]==b[0]=="+" and i in (0,1) and j in (0,1):
        if ac(a[i+1])==ac(b[j+1]):
            return "-",a[2-i],b[2-j]
    if rule=="factor" and op in ("+","-") and a[0]==b[0]=="*" and i in (0,1) and j in (0,1):
        if ac(a[i+1])==ac(b[j+1]):
            return "*",a[i+1],(op,a[2-i],b[2-j])
    if rule=="associate" and op in ("+","*") and j==0:
        if i==0 and a[0]==op:return op,a[1],(op,a[2],b)
        if i==1 and b[0]==op:return op,(op,a,b[1]),b[2]
    if rule=="distribute" and op=="*" and j==0 and i in (0,1):
        f,s=(a,b) if i==0 else (b,a)
        if s[0] in ("+","-"):
            return s[0],("*",f,s[1]),("*",f,s[2])
    raise ValueError("unsupported structural identity")


WITNESSES={
    "cancel":((0,0),),"erase":tuple((i,0) for i in range(5)),
    "sum_cancel":tuple((i,j) for i in (0,1) for j in (0,1)),
    "factor":tuple((i,j) for i in (0,1) for j in (0,1)),
    "associate":((0,0),(1,0)),"distribute":((0,0),(1,0)),
}


def walk(t,path=()):
    if t[0]!="n":
        yield t,path
        yield from walk(t[1],path+(0,))
        yield from walk(t[2],path+(1,))


def moves(t):
    for part,path in walk(t):
        # Candidate ordering stable; all suggested local rules are guarded.
        for rule in RULES:
            if rule=="distribute" and facts(part)[1]<=2:
                continue
            for i,j in WITNESSES[rule]:
                try:
                    after=local(part,rule,i,j)
                except ValueError:
                    continue
                if after!=part:
                    new=replace(t,path,after)
                    if facts(new)[3]<=MAX_NODES:
                        yield new,(path,rule,i,j)


def verify(source_tree,steps,target):
    t=source_tree
    for path,rule,i,j in steps:
        if rule not in RULES or (i,j) not in WITNESSES[rule]:
            return False
        prior=locate(t,path)
        after=local(prior,rule,i,j)
        if prior==after:
            return False
        t=replace(t,path,after)
        if facts(t)[3]>MAX_NODES:
            return False
    return t==target and facts(t)[1]<=2


def priority(t):
    d,m,over,k=facts(t)
    return m,over,k,d


def choose(t,mode,a,deadline):
    states=edges=0
    if facts(t)[1]<=2:return "already_supported",t,(),states,edges
    seen={t};front=[(t,())]
    clipped=False
    for depth in range(a.depth_cap):
        if perf_counter()>=deadline:return "elapsed_cap",None,(),states,edges
        pool=[]
        for state,path in front:
            if states>=a.state_cap:return "state_cap",None,(),states,edges
            states+=1
            for new,action in moves(state):
                if perf_counter()>=deadline:return "elapsed_cap",None,(),states,edges
                if edges>=a.edge_cap:return "edge_cap",None,(),states,edges
                edges+=1
                if new in seen:continue
                seen.add(new)
                plan=path+(action,)
                if facts(new)[1]<=2:
                    return "reachable",new,plan,states,edges
                pool.append((new,plan))
        if not pool:
            return ("search_pruned" if clipped else "catalogue_exhausted"),None,(),states,edges
        if mode=="shortest":
            front=pool
        else:
            k=1 if mode=="greedy" else 16
            clipped|=len(pool)>k
            front=sorted(pool,key=lambda x:priority(x[0]))[:k]
    return "depth_cap",None,(),states,edges


def run(rows,syntax,a):
    result=[]
    for row in rows:
        text=row.get("expression",row.get("equation"))
        if text is None and {"left","right"}<=row.keys():
            text=row["left"]+"="+row["right"]
        try:
            tree=source(text,syntax)
            if facts(tree)[3]>MAX_NODES:
                raise ValueError("initial_rewrite_bound")
        except (Unsupported,ValueError) as exc:
            result.append(dict(id=row["id"],pair=row.get("pair",row["id"]),status="out_of_scope",reason=str(exc)))
            continue
        outputs={}
        for mode in MODES:
            t,cpu=perf_counter(),process_time()
            s,z,proof,states,edges=choose(tree,mode,a,t+a.elapsed_cap)
            checked=z is not None and verify(tree,proof,z)
            if z is not None and not checked:
                raise AssertionError("unverified structural proof")
            outputs[mode]=dict(status=s,proof_state="verified" if checked else "unknown",
                               verified=checked,steps=len(proof) if checked else None,
                               cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-t,
                               states=states,edges=edges,proof=proof,simplified=z,
                               maximum_degree=None if z is None else facts(z)[1])
        if outputs["shortest"]["verified"] and any(v["verified"] and v["steps"]<outputs["shortest"]["steps"]
                                                    for v in outputs.values()):
            raise AssertionError("structural search claimed a nonminimum proof")
        result.append(dict(id=row["id"],pair=row.get("pair",row["id"]),status="in_scope",
                           max_source_degree=facts(tree)[1],source_nodes=facts(tree)[3],modes=outputs))
    valid=[r for r in result if r["status"]=="in_scope"]
    informative=[r for r in valid if r["max_source_degree"]>2]
    summary={k:dict(reachable=sum(r["modes"][k]["verified"] for r in informative),
                    cpu_seconds=sum(r["modes"][k]["cpu_seconds"] for r in valid))
             for k in MODES}
    headroom=[r["id"] for r in informative if r["modes"]["shortest"]["verified"] and
              not r["modes"]["greedy"]["verified"] and not r["modes"]["beam16"]["verified"]]
    return dict(rows=result,in_scope=len(valid),degree_above_two=len(informative),
                modes=summary,shortest_only=headroom,
                notes="Structural degree bound and proof validity only; no scalar coefficient, numerical fit, or equation-solution claims.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True);p.add_argument("--fixture-sha256",required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--threads",choices=(1,),type=int,default=1)
    p.add_argument("--state-cap",type=int,default=1400)
    p.add_argument("--edge-cap",type=int,default=18000)
    p.add_argument("--depth-cap",type=int,default=6)
    p.add_argument("--elapsed-cap",type=float,default=.45)
    a=p.parse_args()
    if not (1<=a.state_cap<=3000 and 1<=a.edge_cap<=50000 and 1<=a.depth_cap<=10 and .05<=a.elapsed_cap<=2):
        p.error("invalid bounded rewrite work")
    raw=a.fixture.read_bytes()
    if len(raw)>256*1024 or sha256(raw).hexdigest()!=a.fixture_sha256:
        p.error("fixture seal mismatch")
    rows=json.loads(raw)["rows"]
    if not 1<=len(rows)<=64 or len({r["id"] for r in rows})!=len(rows):
        p.error("invalid fixture inventory")
    syntax=parser_for()
    t,cpu=perf_counter(),process_time()
    result=run(rows,syntax,a)
    z=dict(schema="vm-neural-polynomial-rewrite-headroom-v1",fixture_sha256=a.fixture_sha256,threads=1,
           caps=dict(states=a.state_cap,edges=a.edge_cap,depth=a.depth_cap,elapsed=a.elapsed_cap),
           cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-t,results=result)
    path=a.out if a.out.suffix==".json" else a.out/"result.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))


if __name__=="__main__":
    main()
