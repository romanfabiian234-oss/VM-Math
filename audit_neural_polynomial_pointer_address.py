"""No-ALU robustness audit for frozen polynomial-pointer address assignments."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from certified_learned_syntax import build
from expression_eval import parse
from learned_polynomial_pointer_trace import select_trace, verify_trace
from portable_optimizer import public_model
from train_polynomial_pointer_compiler import BITS, MAX, SCHEMA, Compiler, graph
from vm_math_affine_neural_expression import normal_form, parser_for


ROOT=Path(__file__).resolve().parent
FIXTURES={
    "held":("tests/fixtures/vm_poly_pointer_held_independent.json","394f701ffe1b48beab56a2c790cd0771e582c4e8d8223a1eabdb4636f3f62071"),
    "scale":("tests/fixtures/vm_poly_pointer_scale_independent.json","333f30796a884f18a25ac39c908ffa1b1a1d765d0ee82f9a97c00106f847b054"),
}
WEIGHTS={
    ("local",37):"b9d0436f01e3ddd98d32d079749695c6fc83f16ad11ac35d11374beae8a917fd",
    ("local",83):"8624a8afd5f6fa54e15286e50813278b1f7f0b78875e8285a3ec7673e31e0c60",
    ("recurrent",37):"7a1627ac4eda43b4fbf67c1c1b0c50b6f889c2ad0495a217dea89ce0c1a2a522",
    ("recurrent",83):"869dad1e8e26b93172a2e383836f8485bc276f9c92b7538d32cda146e7b7d584",
}


def seed_for(data):
    return int.from_bytes(sha256(data.encode()).digest()[:8],"little")


def seeds(row,n,count,scope):
    base=seed_for(row["id"]+"\0"+row["expression"])
    used=set()
    k=0
    while len(used)<count+1:
        if k>128:
            raise ValueError("could not derive distinct address assignments")
        seed=base if k==0 else seed_for(f"vm-poly-address-v1:{scope}:{k}:{row['id']}\0{row['expression']}")
        tags=np.random.default_rng(seed).permutation(1<<BITS)[:n].astype(np.uint8).tobytes()
        k+=1
        if tags in used:
            continue
        used.add(tags)
        yield seed,sha256(tags).hexdigest()


def load_graph(text,syntax):
    normal=normal_form(text,variable=True)
    neural=build(normal,*syntax,max_len=110)
    independent=parse(normal)
    if neural!=independent:
        raise ValueError("certified parser disagrees with independent AST")
    return graph(neural)


def _margin(scores,eligible,target):
    others=[int(i) for i in eligible if int(i)!=target]
    if not others:
        return None
    return float(scores[0,target]-scores[0,others].max())


class Recorder(Compiler):
    """Observe existing score tensors without changing masks or decisions."""
    def reset(self,nodes):
        self.observed=[]
        self.nodes=nodes

    def stage(self,meta,can,live,h):
        scores,h=super().stage(meta,can,live,h)
        choices=torch.nonzero(can[0],as_tuple=False).flatten().tolist()
        select=int(scores.argmax(1)[0])
        continue_margin=float(scores[0,choices].max()-scores[0,MAX]) if choices else None
        self.observed.append(dict(node=select,ready=len(choices),
                                  continue_vs_stop=continue_margin,
                                  chosen_node_margin=_margin(scores,[*choices,MAX],select)))
        return scores,h

    def arguments(self,meta,keys,live,h,selected):
        result=super().arguments(meta,keys,live,h,selected)
        i=int(selected[0])
        if 0<=i<len(self.nodes):
            op,l,r,_=self.nodes[i]
            if op>=0:
                have=torch.nonzero(live[0],as_tuple=False).flatten().tolist()
                margins={k:_margin(s,eligible,gold) if gold in eligible else None
                         for k,s,gold,eligible in zip(("left","right","op"),result,(l,r,op),(have,have,range(4)),strict=True)}
                self.observed[-1]["gold_margins"]=margins
        return result


def independent_trace(nodes,trace):
    # Separate replay of syntax pointers and STOP; no numeric data anywhere.
    done={i for i,(op,_,_,_) in enumerate(nodes) if op<0}
    for event in trace["actions"]:
        i,op,a,b=(event[k] for k in ("node","op","left","right"))
        if not 0<=i<len(nodes) or i in done or a not in done or b not in done or (op,a,b)!=nodes[i][:3]:
            return False
        done.add(i)
    return trace["stop"] and len(done)==len(nodes)


def summarize(model,nodes,seed):
    model.reset(nodes)
    result=select_trace(model,nodes,seed)
    valid=independent_trace(nodes,result)
    expected=result["status"]=="ok"
    if valid!=expected:
        raise ValueError("independent trace replay disagrees with selector")
    if valid:
        verify_trace(nodes,result["actions"])
    mins={}
    for item in model.observed:
        flat=dict(item.get("gold_margins",{}))
        flat.update(continue_vs_stop=item["continue_vs_stop"],chosen_node_margin=item["chosen_node_margin"])
        for k,v in flat.items():
            if v is not None:
                mins[k]=v if k not in mins else min(v,mins[k])
    failed_stage=None
    if not valid:
        if result["reason"]=="pointer_or_opcode_mismatch" and result["actions"]:
            action=result["actions"][-1]
            i=action["node"]
            failed_stage=[k for k,z in (("op",0),("left",1),("right",2))
                          if 0<=i<len(nodes) and nodes[i][z]!=action[k]]
            if not failed_stage:failed_stage=["not_ready_node"]
        else:
            failed_stage=[result["reason"]]
    action_bytes=json.dumps(result["actions"],sort_keys=True,separators=(",",":")).encode()
    return dict(provenance_ok=valid,stop=result["stop"],actions=len(result["actions"]),
                actions_sha256=sha256(action_bytes).hexdigest(),visited_nodes=result["visited_nodes"],
                reason=result["reason"],failure_index=None if valid else len(model.observed)-1,
                failure_heads=failed_stage,minimum_margins=mins,
                failure_scores=model.observed[-1] if not valid and model.observed else None)


def reorder_indices(nodes):
    """Reverse tie order in a valid topological renumbering; preserve slots."""
    assigned={}
    pending=set(range(len(nodes)))
    result=[]
    order=[]
    while pending:
        i=max(j for j in pending if nodes[j][0]<0 or
              (nodes[j][1] in assigned and nodes[j][2] in assigned))
        op,l,r,v=nodes[i]
        assigned[i]=len(result)
        order.append(i)
        result.append((op,assigned[l],assigned[r],v) if op>=0 else nodes[i])
        pending.remove(i)
    if order[-1]!=len(nodes)-1:
        raise ValueError("target must remain last after renumbering")
    return result,order


def panel(model,rows,syntax,count,scope,*,index_layout=False):
    # These successes are syntax/action provenance only; coefficients ignored.
    output=[]
    skipped=Counter()
    for r in rows:
        if r["status"]!="ok":
            skipped[r.get("reason","fixture_refusal")]+=1
            continue
        nodes=load_graph(r["expression"],syntax)
        runs=[]
        for j,(seed,tag) in enumerate(seeds(r,len(nodes),count,scope)):
            res=summarize(model,nodes,seed)
            if j==0 and res!=summarize(model,nodes,seed):
                raise ValueError("default-address trace is not reproducible")
            runs.append(dict(seed=seed,assignment_sha256=tag,default=j==0,**res))
        base=runs[0]
        passed=sum(x["provenance_ok"] for x in runs)
        exact_order=sum(x["actions_sha256"]==base["actions_sha256"] and x["provenance_ok"]
                        for x in runs[1:]) if base["provenance_ok"] else None
        m={}
        for x in runs:
            for key,z in x["minimum_margins"].items():
                m[key]=min(m.get(key,z),z)
        row=dict(id=r["id"],nodes=len(nodes),attempts=len(runs),passed=passed,
                 same_legal_order_as_default=exact_order,worst_margins=m,runs=runs)
        if index_layout:
            other,layout=reorder_indices(nodes)
            control=[dict(seed=seed,assignment_sha256=tag,**summarize(model,other,seed))
                     for seed,tag in seeds(r,len(other),1,scope+"-renumbered")]
            row["index_layout"]=dict(changed=layout!=list(range(len(nodes))),
                                     new_to_original=layout,runs=control)
        output.append(row)
    failure=Counter(k for r in output for z in r["runs"] if not z["provenance_ok"] for k in (z["failure_heads"] or ()))
    return dict(rows=output,graphs=len(output),excluded_semantic_rows=dict(skipped),
                total_assignments=sum(r["attempts"] for r in output),
                passing_assignments=sum(r["passed"] for r in output),
                stable_graphs=sum(r["passed"]==r["attempts"] for r in output),
                default_passing=sum(r["runs"][0]["provenance_ok"] for r in output),
                failure_heads=dict(failure),boundary=scope=="boundary",
                index_layout=None if not index_layout else dict(
                    changed_graphs=sum(r["index_layout"]["changed"] for r in output),
                    passing_defaults=sum(r["index_layout"]["runs"][0]["provenance_ok"] for r in output),
                    passing_fresh=sum(r["index_layout"]["runs"][1]["provenance_ok"] for r in output)))


def boundary_rows():
    def weave(a):
        if len(a)==1:return a[0]
        h=len(a)//2
        return "("+weave(a[:h])+("+" if len(a)%2 else "-")+weave(a[h:])+")"
    return [dict(id=f"synthetic-{2*k-1}",status="ok",
                 expression=weave(["x" if (i+k)%3==0 else str((i+k)%17) for i in range(k)]))
            for k in (22,23,24)]


def load_panel(path,digest):
    raw=path.read_bytes()
    if len(raw)>256*1024 or sha256(raw).hexdigest()!=digest:
        raise ValueError("fixture seal mismatch")
    z=json.loads(raw)["rows"]
    if not 1<=len(z)<=128 or len({r["id"] for r in z})!=len(z):
        raise ValueError("invalid fixture inventory")
    return z


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("local","recurrent"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--weights",type=Path)
    p.add_argument("--permutations",type=int,default=8)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--scale-only",action="store_true")
    p.add_argument("--boundary",action="store_true")
    p.add_argument("--index-layout",action="store_true")
    a=p.parse_args()
    if not 8<=a.permutations<=16:
        p.error("require 8–16 independent alternate address assignments")
    w=a.weights or ROOT/f"checkpoints/neural-poly-pointer-v1-{a.arm}-{a.seed}-step350-weights.npz"
    digest=WEIGHTS[(a.arm,a.seed)]
    if w.stat().st_size>64*1024 or sha256(w.read_bytes()).hexdigest()!=digest:
        p.error("weights seal mismatch")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    values,meta=public_model(w)
    if (meta.get("schema")!=SCHEMA or meta.get("seed")!=a.seed or meta.get("arm")!=a.arm
            or meta.get("steps")!=350 or meta.get("fixture_sha256")!=FIXTURES["held"][1]):
        p.error("unexpected frozen model")
    model=Recorder(a.arm).eval()
    model.load_state_dict(values)
    syntax=parser_for(7 if a.seed==37 else 23)
    t,cpu=perf_counter(),process_time()
    selected=("scale",) if a.scale_only else ("held","scale")
    panels={k:panel(model,load_panel(ROOT/FIXTURES[k][0],FIXTURES[k][1]),syntax,a.permutations,k,
                    index_layout=a.index_layout)
            for k in selected}
    if a.boundary:
        panels["boundary"]=panel(model,boundary_rows(),syntax,a.permutations,"boundary",
                                 index_layout=a.index_layout)
    out=dict(schema="vm-neural-poly-pointer-address-v1",arm=a.arm,seed=a.seed,weights_sha256=digest,
             fixture_sha256={k:FIXTURES[k][1] for k in selected},alternate_assignments=a.permutations,
             cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-t,math_alu_calls=0,
             scope="syntax, pointer/op provenance and STOP only; no coefficient correctness claim",
             results=panels)
    dest=a.out if a.out.suffix==".json" else a.out/"result.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)
    print(json.dumps(dict(seed=a.seed,arm=a.arm,results={k:{x:v for x,v in z.items() if x!="rows"}
                                                        for k,z in panels.items()}),sort_keys=True))


if __name__=="__main__":
    main()
