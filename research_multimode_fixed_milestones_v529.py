"""Check typed renewable/nonrenewable modes and canonical precedence in RCPSP-MM."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from collections import Counter,defaultdict
from itertools import permutations,product
from functools import lru_cache
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import compile_grammar,readings,norm,integer,NUM
from research_rcpsp_dropped_edges_v518 import reaches

STRUCT='97fcb67dc9c521a08db1073cf7d691182db363566b7cd435cd55fa2d5d68e97b'
ARC={10:'31776e005269a8a8324fe73312ab01c1330b3623692020c282ca769cb2a5393d',
     20:'184af2efbc3093abe8648496a0bee2620b10443c1fc33cb69bb3a8cd9fc4d63f',
     30:'c2137fa5bab88e57b92010656f66a6de6331616b8da0f54e86e5cda49e632cf3'}

def canon(raw,size):
    text=raw.decode().splitlines()
    def part(x,y=None):
        a=next(i for i,l in enumerate(text) if l.startswith(x))
        stop=next((i for i,l in enumerate(text) if i>a and y and l.startswith(y)),len(text))
        return [list(map(int,l.split())) for l in text[a+1:stop] if re.fullmatch(r'\s*\d+(?:\s+\d+)*\s*',l)]
    prec=part('PRECEDENCE RELATIONS','REQUESTS/DURATIONS')
    dur=part('REQUESTS/DURATIONS','RESOURCEAVAILABILITIES')
    cap=part('RESOURCEAVAILABILITIES')
    assert len(cap)==1 and len(cap[0])==4 and len(prec)==size+2
    count={i:m for i,m,n,*js in prec};E={(i,j) for i,m,n,*js in prec for j in js}
    assert all(n==len(js) for i,m,n,*js in prec)
    uses=defaultdict(list);v=None
    for j in dur:
        if len(j)==7:v,*j=j
        k,t,*q=j
        assert v and len(q)==4
        uses[v].append((k,t,tuple(q)))
    assert {v:len(r) for v,r in uses.items()}==count
    return tuple(cap[0]),{k:tuple(sorted(v)) for k,v in uses.items()},E

def grammar(g):
    d={k:compile_grammar(x) for k,x in [(a,g[a]) for a in ('renewable_capacity','nonrenewable_capacity','mode_definition','mode_selection')]+[('precedence',sum(g['precedence'].values(),[]))]}
    # These two fixed clause boundaries come from the pinned author renderer;
    # an arbitrary "and" inside the resource list is not a clause boundary.
    d['mode_definition']=[re.compile(t.pattern.replace('(?P<renewable_clause>.+?)',r'(?P<renewable_clause>requires .+? while active)').replace('(?P<nonrenewable_clause>.+?)',r'(?P<nonrenewable_clause>consumes .+?)'),re.I) for t in d['mode_definition']]
    return d

def extract(text,G,size):
    caps={};permitted={};records=[];raw=[];selected=set();plain=0
    for line in (l.strip() for l in text.splitlines() if l.strip()):
        found=[]
        for i,k in enumerate(('renewable_capacity','nonrenewable_capacity')):
            for u in readings(line,G[k]):
                try:found.append((i,norm(u.get('resource',u.get('resource_capitalized',''))),integer(u.get('capacity_text',u.get('capacity_int','')))))
                except ValueError:pass
        if found:
            s={(k,x) for i,k,x in found}
            if len(s)!=1:return None,'ambiguous_capacity_payload'
            k,x=s.pop()
            if k in caps and x!=caps[k]:return None,'conflicting_capacity'
            caps[k]=x
            allowed={i for i,j,z in found}
            permitted[k]=permitted.get(k,{0,1})&allowed
            continue
        def selected_name(m):return norm(m.get('activity',m.get('activity_lower','')))
        defs=readings(line,G['mode_definition'])
        if defs:
            candidates=[]
            for d in defs:
                try:
                    mode=integer(d['mode']);du=integer(d.get('duration_phrase',d.get('duration_int','')))
                    parts=tuple(norm(d[k]) for k in ('renewable_clause','nonrenewable_clause')) if 'demand_text_plain' not in d else (norm(d['demand_text_plain']),)
                    candidates.append((selected_name(d),mode,du,parts))
                except ValueError:pass
            s=set(candidates)
            if len(s)!=1:return None,'ambiguous_mode_statement'
            rec=s.pop();raw.append(rec);plain+=len(rec[3])==1
            continue
        choices=readings(line,G['mode_selection'])
        if choices:
            s={selected_name(x) for x in choices}
            if len(s)!=1:return None,'ambiguous_mode_selection'
            selected|=s;continue
        records.append(line)
    if len(caps)!=4:return None,'missing_typed_capacities'
    keys=sorted(caps)
    R=re.compile(r'(?<!\w)(?:'+ '|'.join(map(re.escape,sorted(keys,key=len,reverse=True)))+r')(?!\w)',re.I)
    data=defaultdict(dict)
    for j,m,d,parts in raw:
        req={}
        for i,part in enumerate(parts):
            seen=list(R.finditer(part));begin=0
            if not seen and not re.match(r'^(?:requires |consumes )?no ',part):return None,'unknown_demand'
            for spl in seen:
                k=norm(spl[0])
                if k in req:return None,'demand_repeated'
                if len(parts)==2:permitted[k]&={i}
                try:req[k]=integer(part[begin:spl.start()])
                except ValueError:return None,'ambiguous_demand'
                begin=spl.end()
            if NUM.search(part[begin:]):return None,'trailing_demand'
        out=d,tuple(req.get(k,0) for k in keys)
        if m in data[j] and out!=data[j][m]:return None,'conflicting_mode'
        data[j][m]=out
    # Infer type only when uniquely fixed by explicit capacity lines or an
    # explicitly typed demand; two categories of two are declared by the source.
    type_order=[]
    for ix in __import__('itertools').combinations(range(4),2):
        if all((0 if i in ix else 1) in permitted[k] for i,k in enumerate(keys)):
            type_order.append((*ix,*(i for i in range(4) if i not in ix)))
    if len(type_order)!=1:return None,'ambiguous_typed_capacity_after_modes'
    order=type_order[0]
    data={n:{k:(d,tuple(v[i] for i in order)) for k,(d,v) in modes.items()} for n,modes in data.items()}
    zero_singletons={j for j,wd in data.items() if len(wd)==1 and all(d==0 and not any(v) for d,v in wd.values())}
    omitted=set(data)-selected
    if len(data)!=size+2 or len(zero_singletons)!=2 or not selected or not selected<=set(data) or not omitted<=zero_singletons:
        return None,'incomplete_modes_or_selection'
    @lru_cache(None)
    def segments(s):
        R=[]
        for k in data:
            if not s.startswith(k):continue
            tail=s[len(k):].strip()
            if not tail:R.append((k,))
            m=re.match(r'^(?:,\s*(?:and\s+)?|and\s+)(.+)$',tail)
            if m:R.extend((k,*x) for x in segments(m[1]))
        return R
    edges=set()
    for l in records:
        S=set()
        for w in readings(l,G['precedence']):
            j=norm(w['predecessor']);st=norm(w.get('successor',w.get('successor_lower',w.get('successor_list',''))))
            if j in data:
                for v in segments(st):S.add((j,v))
        if len(S)>1:return None,'ambiguous_edge'
        if S:
            j,v=S.pop();edges.update((j,k) for k in v)
    if not edges:return None,'no_edges_parsed'
    nodes={j:tuple((k,d,q) for k,(d,q) in sorted(w.items())) for j,w in data.items()}
    return (tuple(caps[keys[i]] for i in order),nodes,edges,plain),None

def match(C,T):
    cap,V,E=C;cx,W,F,_=T
    p_out=defaultdict(set);p_in=defaultdict(set)
    for u,v in E:p_out[u].add(v);p_in[v].add(u)
    t_out=defaultdict(set);t_in=defaultdict(set)
    for u,v in F:t_out[u].add(v);t_in[v].add(u)
    maxiter=0
    C0=Counter(V.values())
    for a,b in product(permutations(range(2)),permutations(range(2,4))):
        P=a+b
        if tuple(cx[i] for i in P)!=cap:continue
        W0={j:tuple((m,d,tuple(v[i] for i in P)) for m,d,v in k) for j,k in W.items()}
        if Counter(W0.values())!=C0:continue
        opt={j:{k for k,c in V.items() if c==w and len(t_in[j])<=len(p_in[k]) and len(t_out[j])<=len(p_out[k])} for j,w in W0.items()}
        def rec(M,dom):
            nonlocal maxiter
            maxiter+=1
            if maxiter>30000:return None
            if not dom:return M
            u=min(dom,key=lambda j:(len(dom[j]),-len(t_in[j])-len(t_out[j]),j))
            for h in sorted(dom[u]):
                if any(v in M and M[v] not in p_out[h] for v in t_out[u]) or any(v in M and M[v] not in p_in[h] for v in t_in[u]):continue
                out={}
                for j,v in dom.items():
                    if j==u:continue
                    opts=v-{h}
                    if j in t_in[u]:opts&=p_in[h]
                    if j in t_out[u]:opts&=p_out[h]
                    if not opts:break
                    out[j]=opts
                else:
                    m=rec(M|{u:h},out)
                    if m is not None:return m
            return None
        m=rec({},opt)
        if m:
            z={(m[u],m[v]) for u,v in F};assert z<=E and len(set(m.values()))==len(V)
            return m,z
    return None,None

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--size',type=int,choices=(10,20,30),required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    G=grammar(json.loads(content(a.root/'rcpsp-mm-structs.json',STRUCT)))
    R=[r for r in map(json.loads,content(a.root/'data.jsonl',SHA).splitlines()) if r['source_family']=='RCPSP-MM' and r['source_instance'].startswith(f'j{a.size}')]
    assert len(R)==100
    f=a.root/f'j{a.size}.mm.zip';content(f,ARC[a.size]);count=Counter();data={}
    with ZipFile(f) as z:
        ns={k.rsplit('/',1)[-1]:k for k in z.namelist()}
        for r in R:
            k=r['source_instance']
            if k not in ns:count['canonical_missing']+=1;continue
            C=canon(z.read(ns[k]),a.size)
            T,why=extract(r['problem_text'],G,a.size)
            if not T:count[why]+=1;continue
            m,e=match(C,T)
            if not m:count['no_verified_profile_subgraph_bijection']+=1;continue
            E=C[2];lost=E-e;rr=reaches(C[1],e)
            mat=sum(v not in rr[u] and u!=min(C[1]) and v!=max(C[1]) for u,v in lost)
            count['missing_edges' if lost else 'complete_graph']+=1
            count['material_case']+=int(mat>0);count['omitted_edge_count']+=len(lost);count['material_edge_count']+=mat
            count['case_contains_plain_mode_with_combined_demand_wording']+=int(T[3]>0)
            data[k]=dict(omitted=len(lost),material=mat,plain_modal_lines=T[3])
    atomic(a.out,dict(route='multimode_canonical_audit_with_fixed_milestones',size=a.size,n=len(R),counts=count,aligned=data,
      notes='Compare mode IDs, durations, whole-project nonrenewable vs per-period renewable resources with subgroup-safe resource-name bijection. The separate marker flags plain mixed resource wording, not a semantic verdict. Cases without canonical files or a strict mapping stay unresolved.'))
if __name__=='__main__':main()
