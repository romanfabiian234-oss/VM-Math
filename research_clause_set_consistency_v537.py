"""Structured clause decoding and training for explicitly single-predecessor statements."""
import argparse,re,json
from itertools import combinations
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random
import torch
from torch.nn import functional as F
from experiment_queue import atomic
from research_schedbench_binding_v510 import SHA,content
from research_rcpsp_milestone_v520 import STRUCTS,grammar,render,readings,norm
from research_clause_direction_grounding_v535 import TRAIN,masked,batch
from research_direction_swap_invariance_v536 import Edge

def case(text,names,parent,desc,root):
    P=sorted([parent,*desc]);masks=[];rows=[]
    for i,j in combinations(range(len(P)),2):
        m=masked(text,names,P[i],P[j])
        if m.count('<a>')!=1 or m.count('<b>')!=1:return None
        h=[0 if k==i else 1 if k==j else 2 for k in range(len(P))]
        y=h[P.index(parent)]
        rows.append((m,y,0,root));masks.append(h)
    return rows,list(zip(*masks)),P.index(parent),root

def synth():
    r=Random(1957);out=[]
    nouns=[a+' '+b for a in ('lime','navy','yellow','paper','square','bronze','eastern','round') for b in ('packet','tray','weave','receipt','note','bundle','ribbon','mixer')]
    for i in range(1500):
        p,q,w=r.sample(nouns,3);txt=r.choice(TRAIN).format(p=p,s=q,t=w)
        y=case(txt,(p,q,w),p,(q,w),'own')
        if y:out.append(y)
    return out

def held(s,man):
    manifest=json.loads(man.read_text())['rcpsp_single_mode_instances']
    allow={r['source_instance'] for r in manifest if r['disposition']=='admission_diagnostics_only'}
    G=grammar(json.loads(content(s/'rcpsp-sm-structs.json',STRUCTS)));rows=[]
    for k in map(json.loads,content(s/'data.jsonl',SHA).splitlines()):
        idx=k['source_instance']
        if idx not in allow:continue
        n=int(re.match(r'j(120|90|60|30)',idx)[1]);d,e=render(k['problem_text'],G,n+2)
        assert d and not e
        caps,V,E,n0=d
        @lru_cache(None)
        def split(st):
            out=[]
            for u in V:
                if not st.startswith(u):continue
                v=st[len(u):].strip()
                if not v:out.append((u,));continue
                z=re.match(r'^(?:,\s*(?:and\s+)?|and\s+)(.+)$',v)
                if z:out.extend((u,*rr) for rr in split(z[1]))
            return out
        for line in k['problem_text'].splitlines():
            R=set()
            for p in readings(line.strip(),G['edge']):
                h=norm(p['predecessor']);st=norm(p.get('successor',p.get('successor_lower',p.get('successor_list',''))))
                if h not in V:continue
                for l in split(st):
                    if all((h,j) in E for j in l):R.add((h,l))
            if len(R)!=1:continue
            a,b=R.pop()
            q=case(line,V,a,b,idx)
            if q:rows.append(q)
    assert len({x[3] for x in rows})==len(allow)
    return rows

def score(m,groups,v):
    raw=[];structured=[]
    for p in range(0,len(groups),16):
        block=groups[p:p+16];flat=sum([q[0] for q in block],[])
        X,Y,_=batch(flat,range(len(flat)),v)
        with torch.inference_mode():z,a=m(X);z=z.log_softmax(1)
        j=0
        for rows,selectors,p0,root in block:
            N=len(rows);s=z[j:j+N];j+=N
            mask=torch.tensor(selectors)
            scores=s[torch.arange(N)[None,:],mask].sum(1)
            q=int(scores.argmax());good=sum(int(w==r[1]) for w,r in zip(s.argmax(1),rows))
            if (scores==scores.max()).sum()>1:q=-1
            st=0 if q<0 else sum(int(x==r[1]) for x,r in zip(selectors[q],rows))
            raw.append((good,N,root)); structured.append((st,N,root,q==p0,q<0,len(selectors)))
    out={'raw_pairs':sum(a for a,b,k in raw),'star_pairs':sum(a for a,b,k,u,j,n in structured),'pairs_total':sum(b for a,b,k in raw),
      'raw_entire_clause':sum(a==b for a,b,k in raw),'star_entire_clause':sum(z for a,b,k,z,j,n in structured),
      'clauses':len(raw),'star_abstains':sum(j for a,b,k,z,j,n in structured),'roots':len({k for a,b,k in raw}),
      'raw_entire_root':sum(all(a==b for a,b,k0 in raw if k0==k) for k in {k for a,b,k in raw}),
      'star_entire_root':sum(all(z for a,b,k0,z,j,n in structured if k0==k) for k in {k for a,b,k in raw})}
    by=defaultdict(list)
    for x in structured:by[x[-1]].append(x)
    out['star_by_vertices']={k:[sum(x[3] for x in g),len(g)] for k,g in by.items()}
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--threads',type=int,required=True);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads);torch.manual_seed(a.seed);rng=Random(a.seed+111)
    tr=synth();test=held(a.root,a.manifest)
    voc={'<a>':2,'<b>':3,'<c>':4}
    for x in sorted({x for q in tr for v,y,p,k in q[0] for x in v}):
        if x not in voc:voc[x]=len(voc)+2
    a0=Edge(len(voc)+2,True);a1=Edge(len(voc)+2,True);a1.load_state_dict(a0.state_dict())
    M={'pair_loss':a0,'pair_plus_clause_loss':a1};O={n:torch.optim.AdamW(v.parameters(),lr=.002) for n,v in M.items()}
    for i in range(950):
        groups=rng.sample(tr,18); rows=sum([v[0] for v in groups],[])
        X,Y,P0=batch(rows,range(len(rows)),voc); mask=torch.tensor([v[1] for v in groups]);parents=torch.tensor([v[2] for v in groups])
        for k,m in M.items():
            o=O[k];o.zero_grad(set_to_none=True);z,p0=m(X)
            loss=F.cross_entropy(z,Y)
            if k=='pair_plus_clause_loss':
                scores=z.view(len(groups),3,3).log_softmax(2)[:,None,:,:].expand(-1,3,-1,-1).gather(3,mask[:,:,:,None]).squeeze(3).sum(2)
                loss+=.35*F.cross_entropy(scores,parents)
            loss.backward();o.step()
    out={}
    for k,m in M.items():
        m.eval();out[k]=score(m,test,voc)
    atomic(a.out,dict(route='single_parent_clause_structured_decode',seed=a.seed,steps=950,comparisons=out,
      notes='Only for assigned one-parent clause scope and complete entity anchors. Fits own synthetic sentences; scores separate RCPSP source parameter groups from admission-diagnostics, not previous V535–536 panel. Translation family is generated. For unrestricted prose the one-parent assumption may not apply.'))
if __name__=='__main__':main()
