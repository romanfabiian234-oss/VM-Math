"""Invert author templates and independently check resource and edge preservation."""
import argparse,json,re,hashlib
from pathlib import Path
from string import Formatter
from zipfile import ZipFile
from collections import Counter,defaultdict
from itertools import permutations
from functools import lru_cache
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content

PSP='acd65524b95108a7ba08c1e512ffc6d028e9ba86a2a898b4462f71953e0f8467'
STRUCTS='6c6df8c07a3b37400a0f06c997ea7e814af5c3f7dd5983fcd3f5e0113964ab4d'
NUM=re.compile(r'(?<!\w)\d+(?!\w)')
def integer(s):
    n=NUM.findall(s)
    if len(n)!=1:raise ValueError('unsupported numeric phrase')
    return int(n[0])
def norm(s):return ' '.join(s.casefold().split())
def compile_grammar(ts):
    out=[]
    for t in dict.fromkeys(ts):
        fields=set();p=''
        for l,k,_,_ in Formatter().parse(t):
            p+=re.escape(l)
            if k:
                group=r'\d+' if k.endswith('_int') else '.+?'
                p+=(f'(?P<{k}>{group})' if k not in fields else f'(?P={k})');fields.add(k)
        out.append(re.compile(p,re.I))
    return out
def readings(s,ps):
    return [m.groupdict() for p in ps if (m:=p.fullmatch(s))]
def canonical(s,expected_nodes=32):
    lines=s.decode().splitlines()
    def section(key,end=None):
        k=next(i for i,z in enumerate(lines) if z.startswith(key))
        e=next((i for i,z in enumerate(lines) if i>k and end and z.startswith(end)),len(lines))
        return [list(map(int,v.split())) for v in lines[k+1:e] if re.fullmatch(r'\s*\d+(?:\s+\d+)*\s*',v)]
    pp=section('PRECEDENCE RELATIONS','REQUESTS/DURATIONS');rq=section('REQUESTS/DURATIONS','RESOURCEAVAILABILITIES');cc=section('RESOURCEAVAILABILITIES')
    assert len(cc)==1 and len(pp)==len(rq)==expected_nodes and len(cc[0])==4
    nodes={i:(d,tuple(a)) for i,m,d,*a in rq}
    E={(i,j) for i,m,n,*js in pp for j in js}
    assert all(m==1 and n==len(js) for i,m,n,*js in pp) and all(m==1 and len(a)==4 for i,m,d,*a in rq)
    return tuple(cc[0]),nodes,E
def grammar(obj):
    return {'cap':compile_grammar(obj['resource_capacity']),
       'act':compile_grammar(sum(obj['activity'].values(),[])),
       'edge':compile_grammar(sum(obj['precedence'].values(),[]))}
def render(t,g,expected_nodes=32):
    caps={};ap={};records=[];other=[]
    parts=[l.strip() for l in t.splitlines() if l.strip()]
    # Only the constraint statements, not instructions/scene introduction.
    for x in parts:
        h=readings(x,g['cap'])
        if len(h):
            pairs=set()
            for y in h:
                try:pairs.add((norm(y['resource']),integer(y.get('capacity_text',y.get('capacity_int','')))))
                except ValueError:continue
            if len(pairs)==1:
                k,q=pairs.pop()
                if k in caps and caps[k]!=q:return None,'conflicting_capacity'
                caps[k]=q;continue
        h=readings(x,g['act'])
        if len(h):
            rs=set()
            for y in h:
                try:rs.add((norm(y['activity']),integer(y.get('duration_phrase',y.get('duration_int',''))),norm(y.get('demand_text',y.get('demand_text_plain','')))))
                except ValueError:continue
            if len(rs)>1:
                # A general activity template may swallow an explicitly named
                # start/finish-marker clause. Accept only when the exact known
                # suffix relationship is the sole difference and payload agrees.
                specific={a for a in rs if all(a==b or (a[1:]==b[1:] and b[0] in (a[0]+' denotes the start milestone and',a[0]+' denotes the finish milestone and')) for b in rs)}
                if len(specific)==1:rs=specific
            if len(rs)==1:
                k,p,q=rs.pop()
                if k in ap and ap[k]!=(p,q):return None,'conflicting_activity'
                ap[k]=(p,q);continue
        records.append(x)
    if len(caps)!=4 or len(ap)!=expected_nodes:return None,'missing_typed_activity_or_capacity'
    keys=tuple(sorted(caps)); pat=re.compile(r'(?<!\w)(?:'+ '|'.join(map(re.escape,sorted(keys,key=len,reverse=True)))+r')(?!\w)',re.I)
    nodes={}
    for name,(dur,s) in ap.items():
        mm=list(pat.finditer(s));req={}
        if not mm and not s.startswith('no renewable '):return None,'unknown_resource_demand'
        last=0
        try:
            for m in mm:
                key=norm(m[0]);v=integer(s[last:m.start()]);last=m.end()
                if key in req:raise ValueError
                req[key]=v
        except ValueError:return None,'ambiguous_demand'
        if NUM.search(s[last:]):return None,'trailing_demand_quantity'
        nodes[name]=dur,tuple(req.get(k,0) for k in keys)
    # Exact segmentation using the full activity dictionary, including names that contain "and".
    @lru_cache(None)
    def seg(s):
        if not s:return [()]
        out=[]
        for k in nodes:
            if not s.startswith(k):continue
            tail=s[len(k):].strip()
            if not tail:out.append((k,));continue
            m=re.match(r'^(?:,\s*(?:and\s+)?|and\s+)(.+)$',tail)
            if m:out.extend((k,*q) for q in seg(m[1]))
        return out
    E=set();valid_lines=0;amb=0
    for x in records:
        pairs=set()
        for rr in readings(x,g['edge']):
            q=norm(rr['predecessor']);ss=norm(rr.get('successor',rr.get('successor_lower',rr.get('successor_list',''))))
            if q in nodes:
                for zz in seg(ss):
                    if zz:pairs.add((q,zz))
        if len(pairs)==1:
            u,vs=pairs.pop();E.update((u,v) for v in vs);valid_lines+=1
        elif pairs:amb+=1
    if amb:return None,'ambiguous_precedence'
    if not E:return None,'no_precedence'
    return (tuple(caps[k] for k in keys),nodes,E,valid_lines),None

def align(c,t):
    cc,cp,ce=c;tc,tp,te,n=t
    plans=[]
    for order in permutations(range(len(cc))):
        if tuple(tc[i] for i in order)!=cc:continue
        transform={n:(d,tuple(v[i] for i in order)) for n,(d,v) in tp.items()}
        if Counter(transform.values())!=Counter(cp.values()):continue
        group=defaultdict(list)
        for k,v in cp.items():group[v].append(k)
        domains={n:group[v] for n,v in transform.items()}
        # Start/finish share numeric profile; zero indegree/outdegree distinguishes direction.
        indeg=Counter(v for u,v in te);outdeg=Counter(u for u,v in te)
        ci=Counter(v for u,v in ce);co=Counter(u for u,v in ce)
        ranks=sorted(tp,key=lambda k:len(domains[k]))
        stack=[({},set())]
        for n in ranks:
            new=[]
            for a,b in stack:
                for k in domains[n]:
                    if k not in b:
                        new.append((a|{n:k},b|{k}))
            stack=new
            if len(stack)>10000:return None,'too_many_possible_mappings'
        for mp,b in stack:
            et={(mp[a],mp[b]) for a,b in te}
            valid=len(et&ce)
            plans.append((valid,len(et-ce),len(ce-et),order,mp,et))
    if not plans:return None,'no_profile_bijection'
    plans.sort(key=lambda q:(q[1]+q[2],q[1],-q[0]))
    z=plans[0]
    # For conflicts, require every equally plausible best mapping to imply the same counts.
    if len(plans)>1 and any(x[:3]!=z[:3] for x in plans if x[1]+x[2]==z[1]+z[2]):return None,'uncertain_graph_alignment'
    return z,None

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--bench',type=Path,required=True)
    p.add_argument('--zip',type=Path,required=True);p.add_argument('--structs',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    g=grammar(json.loads(content(a.structs,STRUCTS)));content(a.zip,PSP)
    data=[r for r in map(json.loads,content(a.bench,SHA).splitlines()) if r['source_family']=='RCPSP-SM' and r['source_instance'].startswith('j30')]
    report={};counts=Counter()
    with ZipFile(a.zip) as z:
        names={n.rsplit('/',1)[-1]:n for n in z.namelist()}
        for x in data:
            k=x['source_instance']
            if k not in names:counts['canonical_missing']+=1;continue
            can=canonical(z.read(names[k]));body,reason=render(x['problem_text'],g)
            if reason:counts[reason]+=1;continue
            q,reason=align(can,body)
            if reason:counts[reason]+=1;continue
            ok,foreign,missing,order,mp,et=q
            counts['aligned_exactly' if not (foreign or missing) else 'aligned_but_edge_difference']+=1
            report[k]=dict(preserved_edges=ok,missing_edges=missing,unexpected_edges=foreign,bks=x['bks'])
    atomic(a.out,dict(route='rcpsp_template_milestone_exact_disambiguation',cases=len(data),counts=counts,case_summary=report,
      notes='White-box inversion of author-owned generators over pinned official original project instances. Validates graph only after a full typed duration/demand/capacity bijection; no private text or template strings copied into the report. Not natural-language accuracy.'))
if __name__=='__main__':main()
