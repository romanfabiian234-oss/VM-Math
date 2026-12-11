"""NLGraph shortest-path goal switch with exact solver verification; no neural fit."""
import argparse
from collections import Counter, defaultdict, deque
import hashlib
import heapq
import json
from pathlib import Path
import re
import networkx as nx

HEADER=re.compile(r"In an undirected graph, the nodes are numbered from 0 to (\d+), and the edges are:")
EDGE=re.compile(r"an edge between node (\d+) and node (\d+) with weight (\d+)[,.]")
QUERY=re.compile(r"Q: Give the shortest path from node (\d+) to node (\d+)\.")
ANSWER=re.compile(r"The shortest path from node (\d+) to node (\d+) is ([\d,]+) with a total weight of (\d+)")
SHAS={"train":"edd844dcda38d6071dda1a8acb5717cf753e285e73e8ed47b64181a6a338d381",
      "test":"ca512783de93cf6b2dfbabba880d579b41db59f0df698bf2a6df2b41e7d8f81b"}

def parse(row):
    lines=row["question"].splitlines()
    head=HEADER.fullmatch(lines[0]); goal=QUERY.fullmatch(lines[-2])
    if not (head and goal and lines[-1]=="A:"): raise ValueError("unknown template")
    n=int(head[1])+1
    s,t=map(int,goal.groups())
    g=nx.Graph()
    g.add_nodes_from(range(n))
    for line in lines[1:-2]:
        m=EDGE.fullmatch(line)
        if m is None: raise ValueError("unparsed edge")
        u,v,w=map(int,m.groups())
        if u==v or w<1 or max(u,v)>=n or g.has_edge(u,v): raise ValueError("invalid edge")
        g.add_edge(u,v,weight=w)
    if s==t or max(s,t)>=n: raise ValueError("invalid endpoint")
    return g,s,t

def identity(g):
    return len(g),g.size(),tuple(sorted(d for _,d in g.degree())),tuple(sorted(d["weight"] for _,_,d in g.edges(data=True)))

def duplicate(g, gs):
    return any(nx.is_isomorphic(g,h,edge_match=lambda a,b:a["weight"]==b["weight"]) for h in gs)

def floyd(g,weight):
    n=len(g)
    d=[[float("inf")]*n for _ in g]
    for i in g: d[i][i]=0
    for u,v,e in g.edges(data=True):d[u][v]=d[v][u]=weight(e["weight"])
    for k in g:
        for i in g:
            for j in g:
                d[i][j]=min(d[i][j],d[i][k]+d[k][j])
    return d

def endpoints(line):
    m=re.search(r"\bfrom node (\d+) to node (\d+)\b",line)
    if not m: raise ValueError("no explicit endpoints")
    return tuple(map(int,m.groups()))

def grounded(line):
    s,t=endpoints(line)
    wanted=re.fullmatch(r"(?:Using|Consider) .+? from node \d+ to node \d+, (?:minimize (total weight|edge count) and ignore (total weight|edge count)|ignore (total weight|edge count) and minimize (total weight|edge count)); ignore node \d+ as an endpoint\.",line)
    if not wanted: raise ValueError("absolute scope unknown")
    pos,neg=(wanted[1],wanted[2]) if wanted[1] else (wanted[4],wanted[3])
    if pos==neg: raise ValueError("conflicting goal")
    return s,t,pos

def analyze(train,test):
    tr=defaultdict(list); te=defaultdict(list); c=Counter(); metrics=Counter()
    for row in train.values():
        g,_,_=parse(row); tr[identity(g)].append(g)
    for row in test.values():
        c["source_rows"]+=1
        g,s,t=parse(row); k=identity(g)
        if duplicate(g,tr[k]):c["isomorphic_with_train"]+=1;continue
        if duplicate(g,te[k]):c["isomorphic_duplicate_in_test"]+=1;continue
        te[k].append(g)
        c["disjoint_graphs"]+=1
        m=ANSWER.fullmatch(row["answer"])
        if not m: c["nonmatching_source_label_format"]+=1;continue
        p=list(map(int,m[3].split(",")))
        if (int(m[1]),int(m[2]))!=(s,t) or (p[0],p[-1])!=(s,t) or not all(g.has_edge(i,j) for i,j in zip(p,p[1:])):
            c["invalid_source_path"]+=1;continue
        d=floyd(g,lambda w:w); hop=floyd(g,lambda w:1)
        if d[s][t]!=nx.dijkstra_path_length(g,s,t) or hop[s][t]!=nx.shortest_path_length(g,s,t):
            raise ValueError("independent implementations disagree")
        if sum(g[i][j]["weight"] for i,j in zip(p,p[1:]))!=d[s][t] or int(m[4])!=d[s][t]:
            c["nonoptimal_source_path"]+=1;continue
        c["checked_source_paths"]+=1
        scale=len(g)+1
        d2=floyd(g,lambda w:w*scale+1)
        best_hops_among_weight_optimal=int(d2[s][t])%scale
        # Same selection is impossible when these differ, regardless of weight ties.
        if best_hops_among_weight_optimal<=hop[s][t]:continue
        c["path_optima_disjoint"]+=1
        distractor=next(i for i in g if i not in (s,t))
        ga=[]; la=[]
        for a,b,order in (("total weight","edge count",0),("edge count","total weight",1)):
            phrase=f"minimize {a} and ignore {b}" if order==0 else f"ignore {b} and minimize {a}"
            q=f"Using paths from node {s} to node {t}, {phrase}; ignore node {distractor} as an endpoint."
            truth=(s,t,a)
            ground=grounded(q)==truth
            lexical=endpoints(q)+( ("total weight" if "total weight" in q else "edge count"), )==truth
            # Control with correct goal but positional last-node endpoint interpretation.
            naive=tuple(map(int,re.findall(r"node (\d+)",q)[-2:]))+(a,)==truth
            ga.append(ground);la.append(lexical)
            metrics.update({"authored_questions":1,"clause_grounded":int(ground),
                            "keyword_with_bound_endpoints":int(lexical),"last_two_with_oracle_goal":int(naive)})
        metrics.update({"pairs":1,"clause_grounded_pairs":int(all(ga)),"keyword_pairs":int(all(la))})
    return {"counts":c,"scores":metrics,"route":"matched_ready" if c["path_optima_disjoint"]>=8 else "insufficient"}

def read(name,path):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=SHAS[name]:raise ValueError("source digest mismatch")
    return json.loads(b)

def main():
    p=argparse.ArgumentParser()
    for arg in ("train","test","out"):p.add_argument("--"+arg,required=True)
    p.add_argument("--threads",type=int,choices=[1],default=1)
    p.add_argument("--receipt")
    a=p.parse_args()
    if a.receipt:
        x=json.loads(Path(a.receipt).read_text())
        if x["route"] not in ("matched_ready","insufficient"):raise ValueError("unexpected route")
        score=x["scores"]
        r={"route":"no_fit","paired_counts":score,"next":"test a held surface shift on authored or independently reviewed variants, not a parser expansion alone"}
    else:r=analyze(read("train",a.train),read("test",a.test))
    with open(a.out,"x",encoding="utf-8") as out:json.dump(r,out,indent=2,sort_keys=True)
if __name__=="__main__":main()
