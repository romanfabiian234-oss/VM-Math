"""Bounded exact offline headroom for arithmetic DAG register schedules."""
import argparse
from collections import deque
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time


OPS={"+","-","*","/",0,1,2,3}
MAX_NODES=24
MAX_ROWS=128


def _name(i):
    return None if i is None else f"n{i}"


def _ids(mask):
    while mask:
        low=mask&-mask
        yield low.bit_length()-1
        mask^=low


def load_case(row):
    n=len(row["nodes"])
    leaves=row["leaves"]
    cap=row["capacity"]
    if type(cap) is not int or cap not in (3,4) or not 1<=n<=MAX_NODES or not 1<=len(leaves)<=32:
        raise ValueError("fixture graph bounds")
    if any(type(x) is not str or len(x)>12 or not x.lstrip("-").isascii()
           or not x.lstrip("-").isdigit() or x.count("-")>1 for x in leaves):
        raise ValueError("leaves must be explicit small signed integers")
    graph=[]
    for j,node in enumerate(row["nodes"]):
        if not isinstance(node,(list,tuple)) or len(node)!=3 or node[0] not in OPS or type(node[0]) is bool:
            raise ValueError("typed binary node required")
        names={f"n{i}":i for i in range(j)} | {f"l{i}":-1 for i in range(len(leaves))}
        if any(x not in names for x in node[1:]):
            raise ValueError("forward or missing operand")
        graph.append(tuple(names[x] for x in node[1:]))
    targets={f"n{i}":i for i in range(n)}
    if row["target"] not in targets:
        raise ValueError("invalid target")
    return tuple(graph),targets[row["target"]],cap


def certificate(graph,target,cap,actions,*,complete):
    """Separate set-based trace replay checks reads before destructive writes."""
    resident=set()
    high=0
    computed=set()
    repeated=0
    for i,release in actions:
        if not 0<=i<len(graph) or i in resident or any(j>=0 and j not in resident for j in graph[i]):
            return dict(valid=False,peak=high,recomputations=repeated)
        if release is not None:
            if release not in resident:
                return dict(valid=False,peak=high,recomputations=repeated)
            resident.remove(release)
        if len(resident)>=cap:
            return dict(valid=False,peak=high,recomputations=repeated)
        if i in computed:
            repeated+=1
        computed.add(i)
        resident.add(i)
        high=max(high,len(resident))
    exact=target in resident
    return dict(valid=exact==complete,peak=high,recomputations=repeated)


class Case:
    def __init__(self, graph,target,capacity):
        self.g=graph
        self.target=target
        self.cap=capacity
        self.target_bit=1<<target
        self.need=tuple(sum(1<<i for i in set(ops) if i>=0) for ops in graph)
        self.pressure=[]
        for a,b in graph:
            x=self.pressure[a] if a>=0 else 0
            y=self.pressure[b] if b>=0 else 0
            self.pressure.append(max(1,x,y) if a==b or x!=y or not x else x+1)
        self.ancestors=0
        def gather(i):
            if i>=0 and not (self.ancestors & (1<<i)):
                self.ancestors|=1<<i
                for j in graph[i]:
                    gather(j)
        gather(target)
        self.ids=tuple(_ids(self.ancestors))

    def successors(self,state,nodes=None):
        release=tuple(_ids(state)) if state.bit_count()==self.cap else (None,)
        for i in self.ids if nodes is None else nodes:
            bit=1<<i
            if state&bit or self.need[i]&~state:
                continue
            for j in release:
                yield (state if j is None else state^(1<<j))|bit,(i,j)

    def plan(self,state):
        # Target-specific postorder; evaluate high register-pressure child
        # first, and do not plan subgraphs whose result is already resident.
        order=[]
        seen=state
        def walk(i):
            nonlocal seen
            if i<0 or seen&(1<<i):
                return
            for j in sorted(set(self.g[i]),key=lambda k:(-(self.pressure[k] if k>=0 else 0),k)):
                walk(j)
            order.append(i)
            seen|=1<<i
        walk(self.target)
        return order

    def shortest(self, state_cap, edge_cap):
        queue=deque([0])
        previous={0:None}
        edges=expanded=0
        while queue:
            if expanded==state_cap:
                return "state_cap",[],expanded,edges
            state=queue.popleft()
            expanded+=1
            for nxt,action in self.successors(state):
                if edges==edge_cap:
                    return "edge_cap",[],expanded,edges
                edges+=1
                if nxt in previous:
                    continue
                previous[nxt]=(state,action)
                if nxt&self.target_bit:
                    path=[]
                    while nxt:
                        nxt,action=previous[nxt]
                        path.append(action)
                    return "solved",path[::-1],expanded,edges
                queue.append(nxt)
        return "infeasible",[],expanded,edges

    def heuristic(self, *, lookahead, action_cap, edge_cap):
        state=0
        path=[]
        visited={0}
        edges=0
        for _ in range(action_cap):
            plan=self.plan(state)
            future={}
            for j in plan:
                for k in set(self.g[j]):
                    if k>=0:
                        future[k]=future.get(k,0)+1
            options=[]
            index={i:j for j,i in enumerate(plan)}
            for nxt,(i,j) in self.successors(state,plan):
                if edges==edge_cap:
                    return "edge_cap",path,len(visited),edges
                edges+=1
                if nxt in visited:
                    continue
                # Next use is measured after the current operation reads.
                # Dead/no-future values have maximal distance.
                if j is None:
                    when,num=MAX_NODES+1,0
                else:
                    upcoming=[k for k,z in enumerate(plan) if z!=i and j in self.g[z]]
                    when=upcoming[0] if upcoming else MAX_NODES+1
                    num=future.get(j,0)-int(j in self.g[i])
                key=(index[i],-when,num,-self.pressure[i],i,-1 if j is None else j)
                if lookahead:
                    next_plan=self.plan(nxt)
                    # Count projected recompute misses and whether the next
                    # demanding node forces immediate eviction of a live value.
                    next_ready=next((k for k in next_plan if not (self.need[k]&~nxt)),self.target)
                    next_pressure=self.pressure[next_ready]
                    key=(len(next_plan),next_pressure,*key)
                options.append((key,nxt,(i,j)))
            if not options:
                return "dead_end",path,len(visited),edges
            _,state,action=min(options)
            path.append(action)
            if state&self.target_bit:
                return "solved",path,len(visited),edges
            visited.add(state)
        return "action_cap",path,len(visited),edges


def score(rows,args):
    result=[]
    for row in rows:
        graph,target,cap=load_case(row)
        case=Case(graph,target,cap)
        opt=case.shortest(args.state_cap,args.edge_cap)
        greedy=case.heuristic(lookahead=False,action_cap=args.action_cap,edge_cap=args.edge_cap)
        peek=case.heuristic(lookahead=True,action_cap=args.action_cap,edge_cap=args.edge_cap)
        detail={}
        for key,(status,path,explored,edges) in zip(("optimum","greedy","lookahead"),(opt,greedy,peek),strict=True):
            cert=certificate(graph,target,cap,path,complete=status=="solved")
            if not cert["valid"]:
                raise AssertionError("invalid benchmark trace")
            detail[key]=dict(status=status,operations=len(path),explored=explored,edges=edges,
                             certificate=cert,trace=[dict(node=_name(i),evict=_name(j)) for i,j in path])
        if opt[0]=="solved" and any(z[0]=="solved" and len(z[1])<len(opt[1]) for z in (greedy,peek)):
            raise AssertionError("baseline beat certified minimum")
        best=len(opt[1]) if opt[0]=="solved" else None
        regrets={k:v["operations"]-best if best is not None and v["status"]=="solved" else None
                 for k,v in detail.items() if k!="optimum"}
        result.append(dict(id=row["id"],pair=row.get("pair",row["id"]),capacity=cap,
                           nodes=len(graph),ancestors=len(case.ids),modes=detail,regrets=regrets,
                           optimum_beats_both_solved=all(x is not None and x>0 for x in regrets.values()),
                           optimum_only=best is not None and all(v["status"]!="solved"
                               for k,v in detail.items() if k!="optimum")))
    summary={}
    for key in ("optimum","greedy","lookahead"):
        vals=[x["modes"][key] for x in result]
        coverage={}
        for v in vals:
            coverage[v["status"]]=coverage.get(v["status"],0)+1
        reg=[x["regrets"].get(key) for x in result if x["regrets"].get(key) is not None]
        summary[key]=dict(coverage=coverage,mean_operation_regret=(sum(reg)/len(reg) if reg else None),
                          regret_count=len(reg),nonzero_regret=sum(x>0 for x in reg))
    return dict(rows=result,summary=summary,total=len(result),
                beats_both_solved=sum(x["optimum_beats_both_solved"] for x in result),
                optimum_only=sum(x["optimum_only"] for x in result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",required=True,type=Path)
    p.add_argument("--fixture-sha256",required=True)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--state-cap",type=int,default=20000)
    p.add_argument("--edge-cap",type=int,default=850000)
    p.add_argument("--action-cap",type=int,default=96)
    a=p.parse_args()
    if not (1<=a.state_cap<=25000 and 1<=a.edge_cap<=2_000_000 and 1<=a.action_cap<=192):
        p.error("invalid bounded search caps")
    raw=a.fixture.read_bytes()
    if len(raw)>256*1024 or sha256(raw).hexdigest()!=a.fixture_sha256:
        p.error("fixture digest or length disagrees")
    data=json.loads(raw)
    rows=data["rows"]
    if not 1<=len(rows)<=MAX_ROWS or len({x["id"] for x in rows})!=len(rows):
        p.error("invalid fixture inventory")
    t,cpu=perf_counter(),process_time()
    result=score(rows,a)
    out=dict(schema="vm-neural-dag-register-headroom-v1",fixture_sha256=a.fixture_sha256,
             state_cap=a.state_cap,edge_cap=a.edge_cap,action_cap=a.action_cap,threads=1,
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu,results=result)
    dest=a.out if a.out.suffix==".json" else a.out/"result.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)
    print(json.dumps({k:v for k,v in result.items() if k!="rows"},sort_keys=True))


if __name__=="__main__":
    main()
