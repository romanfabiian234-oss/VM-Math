"""Pre-fit bounded headroom audit for larger arithmetic DAG register scheduling."""
import argparse
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path
import re
from time import perf_counter, process_time

from audit_neural_dag_register_headroom import Case, OPS, certificate


MODES=("exact","greedy","lookahead","beam32","beam64","astar256")


def load_case(row):
    n=len(row["nodes"]); leaves=row["leaves"]; cap=row["capacity"]
    if (type(cap) is not int or cap not in (4,5,6) or not 24<=n<=36
            or not 1<=len(leaves)<=32 or any(type(z) is not str or
            re.fullmatch(r"-?[0-9]{1,10}",z,re.ASCII) is None for z in leaves)):
        raise ValueError("scaled graph bounds")
    g=[]
    leaf={f"l{i}":-1 for i in range(len(leaves))}
    for j,node in enumerate(row["nodes"]):
        if not isinstance(node,(list,tuple)) or len(node)!=3 or type(node[0]) is bool or node[0] not in OPS:
            raise ValueError("typed binary node required")
        ids=leaf|{f"n{i}":i for i in range(j)}
        if any(x not in ids for x in node[1:]):
            raise ValueError("forward or missing operand")
        g.append(tuple(ids[x] for x in node[1:]))
    target={f"n{i}":i for i in range(n)}
    if row["target"] not in target:
        raise ValueError("invalid target")
    return Case(tuple(g),target[row["target"]],cap)


def exact(case, args, deadline, *, state_cap=None):
    # Count not-yet-resident required DAG nodes. This is an admissible lower
    # bound: every such distinct node must be written at least once.
    if state_cap is None:
        state_cap=args.state_cap
    heap=[(len(case.plan(0)),0,0)]
    dist={0:0}; previous={}
    states=edges=0
    action_capped=False
    while heap:
        if perf_counter()>=deadline:
            return "elapsed_cap",[],states,edges
        _,neg_g,state=heappop(heap)
        g=-neg_g
        if g!=dist[state]:
            continue
        if state&case.target_bit:
            path=[]
            while state:
                state,edge=previous[state]
                path.append(edge)
            return "solved",path[::-1],states,edges
        if states>=state_cap:
            return "state_cap",[],states,edges
        states+=1
        if g>=args.action_cap:
            action_capped=True
            continue
        for nxt,edge in case.successors(state):
            if edges>=args.edge_cap:
                return "edge_cap",[],states,edges
            edges+=1
            if g+1 >= dist.get(nxt,args.action_cap+1):
                continue
            h=len(case.plan(nxt))
            if g+1+h>args.action_cap:
                action_capped=True
                continue
            dist[nxt]=g+1
            previous[nxt]=(state,edge)
            # On an equal admissible total, finish the deeper proof first.
            heappush(heap,(g+1+h,-g-1,nxt))
    return "action_cap" if action_capped else "infeasible",[],states,edges


def greedy(case,args,deadline,*,peek):
    state=0; chosen=[]; seen={0}; edges=states=0
    for _ in range(args.action_cap):
        if perf_counter()>=deadline:
            return "elapsed_cap",chosen,states,edges
        states+=1
        plan=case.plan(state)
        order={i:j for j,i in enumerate(plan)}
        use={}
        for pos,j in enumerate(plan):
            for k in set(case.g[j]):
                if k>=0:
                    use.setdefault(k,[]).append(pos)
        opts=[]
        for nxt,(i,j) in case.successors(state,plan):
            if edges>=args.edge_cap:
                return "edge_cap",chosen,states,edges
            edges+=1
            if nxt in seen:
                continue
            later=[z for z in use.get(j,()) if z!=order[i]]
            distance=later[0] if later else len(case.g)+1
            key=(order[i],-distance,len(later),-case.pressure[i],i,-1 if j is None else j)
            if peek:
                future=case.plan(nxt)
                next_ready=next((k for k in future if not (case.need[k]&~nxt)),case.target)
                key=(len(future),case.pressure[next_ready],*key)
            opts.append((key,nxt,(i,j)))
        if not opts:
            return "dead_end",chosen,states,edges
        _,state,action=min(opts)
        chosen.append(action)
        if state&case.target_bit:
            return "solved",chosen,states,edges
        seen.add(state)
    return "action_cap",chosen,states,edges


def beam(case,args,deadline,width):
    frontier={0:()}
    admitted={0}
    states=edges=0
    for _ in range(args.action_cap):
        next_layer={}
        for state,path in frontier.items():
            if perf_counter()>=deadline:
                return "elapsed_cap",list(path),states,edges
            states+=1
            for nxt,edge in case.successors(state):
                if edges>=args.edge_cap:
                    return "edge_cap",list(path),states,edges
                edges+=1
                if nxt in admitted or nxt in next_layer:
                    continue
                trace=path+(edge,)
                if nxt&case.target_bit:
                    return "solved",list(trace),states,edges
                plan=case.plan(nxt)
                ready=[i for i in plan if not case.need[i]&~nxt]
                # Prefer fewer outstanding obligations, then more available
                # choices and lower pressure on the next demanded operation.
                key=(len(plan),-len(ready),case.pressure[ready[0]] if ready else len(case.g),nxt)
                next_layer[nxt]=(key,trace)
        if not next_layer:
            return "beam_exhausted",list(next(iter(frontier.values()))),states,edges
        below=sorted(next_layer.items(),key=lambda x:x[1][0])[:width]
        frontier={s:x[1] for s,x in below}
        admitted.update(frontier)
    return "action_cap",list(next(iter(frontier.values()))),states,edges


def run(rows,args):
    entries=[]
    for row in rows:
        case=load_case(row)
        modes={}
        for name in MODES:
            begin,cpu=perf_counter(),process_time()
            deadline=begin+args.elapsed_cap
            if name=="exact":
                status,path,states,edges=exact(case,args,deadline)
            elif name=="astar256":
                status,path,states,edges=exact(case,args,deadline,state_cap=min(256,args.state_cap))
            elif name in ("greedy","lookahead"):
                status,path,states,edges=greedy(case,args,deadline,peek=name=="lookahead")
            else:
                status,path,states,edges=beam(case,args,deadline,int(name[4:]))
            wall_used,cpu_used=perf_counter()-begin,process_time()-cpu
            checked=certificate(case.g,case.target,case.cap,path,complete=status=="solved")
            if not checked["valid"]:
                raise AssertionError("illegal structural witness")
            modes[name]=dict(status=status,score="feasible" if status=="solved" else
                             "infeasible" if status=="infeasible" else "unknown",
                             operations=len(path) if status=="solved" else None,partial_operations=len(path),
                             state_expansions=states,edge_visits=edges,wall_seconds=wall_used,cpu_seconds=cpu_used,
                             certificate=checked,trace=[dict(node=f"n{i}",evict=None if j is None else f"n{j}")
                                                        for i,j in path])
        optimum=modes["exact"]["operations"]
        fast=[modes[x]["operations"] for x in MODES[1:] if modes[x]["operations"] is not None]
        best=min(fast) if fast else None
        if optimum is not None and best is not None and best<optimum:
            raise AssertionError("a heuristic beat the minimum")
        if modes["exact"]["score"]=="infeasible" and best is not None:
            raise AssertionError("infeasible claim conflicts with a certified witness")
        entries.append(dict(id=row["id"],pair=row.get("pair",row["id"]),nodes=len(case.g),
                            relevant_nodes=len(case.ids),capacity=case.cap,modes=modes,exact_operations=optimum,
                            best_deterministic_operations=best,
                            best_regret=None if optimum is None or best is None else best-optimum))
    summary={}
    for key in MODES:
        runs=[r["modes"][key] for r in entries]
        statuses={}
        for r in runs:
            statuses[r["status"]]=statuses.get(r["status"],0)+1
        end=[r["modes"][key]["operations"]-r["exact_operations"] for r in entries
             if r["modes"][key]["operations"] is not None and r["exact_operations"] is not None]
        summary[key]=dict(statuses=statuses,exact_overlap=len(end),mean_operation_regret=sum(end)/len(end) if end else None,
                          wall_seconds=sum(x["wall_seconds"] for x in runs),cpu_seconds=sum(x["cpu_seconds"] for x in runs),
                          edge_visits=sum(x["edge_visits"] for x in runs))
    overlap={}
    for i,key in enumerate(MODES):
        for other in MODES[i+1:]:
            both=[r for r in entries if all(r["modes"][k]["operations"] is not None for k in (key,other))]
            gap=[r["modes"][other]["operations"]-r["modes"][key]["operations"] for r in both]
            overlap[f"{key}:{other}"]=dict(both_solved=len(gap),left_better=sum(x>0 for x in gap),
                                           right_better=sum(x<0 for x in gap),
                                           mean_right_minus_left=sum(gap)/len(gap) if gap else None)
    missing=[r["id"] for r in entries if r["exact_operations"] is not None and r["best_deterministic_operations"] is None]
    gap=[r for r in entries if (r["best_regret"] or 0)>=2 or r["id"] in missing]
    # This is a pragmatic pre-fit threshold, not a claim that symmetry or
    # recurrence is useful. Exact cap outcomes never count as learning wins.
    gate=len(gap)>=3 and len({r["pair"] for r in gap})>=2
    return dict(rows=entries,summary=summary,pairwise_overlap=overlap,
                exact_unknown=[r["id"] for r in entries if r["modes"]["exact"]["score"]=="unknown"],
                known_missing_all_heuristics=missing,
                known_gap_two_plus=[r["id"] for r in gap if r["id"] not in missing],
                headroom_gate=gate,headroom_rule=">=3 exact-known cases from >=2 source groups with best deterministic missed or >=2 extra arithmetic operations")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",required=True,type=Path)
    p.add_argument("--fixture-sha256",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--state-cap",type=int,default=25000)
    p.add_argument("--edge-cap",type=int,default=220000)
    p.add_argument("--action-cap",type=int,default=108)
    p.add_argument("--elapsed-cap",type=float,default=1.0)
    a=p.parse_args()
    if not (1<=a.state_cap<=50000 and 1<=a.edge_cap<=500000 and 1<=a.action_cap<=160 and .05<=a.elapsed_cap<=4):
        p.error("invalid scale caps")
    raw=a.fixture.read_bytes()
    if len(raw)>256*1024 or sha256(raw).hexdigest()!=a.fixture_sha256:
        p.error("fixture digest or length disagrees")
    rows=json.loads(raw)["rows"]
    if not 1<=len(rows)<=64 or len({r["id"] for r in rows})!=len(rows):
        p.error("invalid fixture inventory")
    t,cpu=perf_counter(),process_time()
    result=run(rows,a)
    z=dict(schema="vm-neural-dag-register-scale-v1",fixture_sha256=a.fixture_sha256,threads=1,
           config=dict(state_cap=a.state_cap,edge_cap=a.edge_cap,action_cap=a.action_cap,
                       elapsed_cap=a.elapsed_cap,astar_state_cap=min(256,a.state_cap)),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu,results=result)
    dest=a.out if a.out.suffix==".json" else a.out/"result.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(z,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))


if __name__=="__main__":
    main()
