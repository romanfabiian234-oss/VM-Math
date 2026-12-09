"""Propositional local application certificates, compared with author closing terms."""
import argparse, re
from collections import Counter,defaultdict
from pathlib import Path
from audit_leandojo_exports_v281 import EXPECTED,alpha,check_source,connected,hashtext,norm,parts,select,valid
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
NAME=re.compile(r"[A-Za-z][A-Za-z_0-9']{0,19}")
ATOM=re.compile(r"[A-Za-z][A-Za-z_0-9']{0,19}")
def split(t):
    if len(t)==3 and t[1]=='→' and ATOM.fullmatch(t[0]) and ATOM.fullmatch(t[2]):
        return t[0],t[2]
def certify(state,cmd):
    q=parts(state)
    if not q or len(q[1])!=1:return
    ctx,(goal,)=q
    props={k for k,v in ctx.items() if v==('Prop',)}
    if goal not in props:return
    fs={k:(a,b) for k,v in ctx.items() if (pair:=split(v)) and (a:=pair[0]) in props and (b:=pair[1]) in props}
    xs=defaultdict(set)
    for k,v in ctx.items():
        if len(v)==1 and v[0] in props:xs[v[0]].add(k)
    if goal in xs:return None
    chains=set();Outer={f for f,(_,b) in fs.items() if b==goal}
    for f in Outer:
        a,_=fs[f]
        for h in xs[a]:chains.add((f,h))
        for g,(u,v) in fs.items():
            if v!=a or u in {a,goal}:continue
            for h in xs[u]:chains.add((f,g,h))
    m=re.fullmatch(r"exact\s+([A-Za-z_0-9'\s()]+)",cmd.strip())
    if not m:return
    tokens=re.findall(r"\w[\w']*|\S",m[1])
    def strip_outer(t):
        while len(t)>=3 and t[0]=='(' and t[-1]==')':
            inside=t[1:-1]
            if sum(x=='(' for x in inside)!=sum(x==')' for x in inside):break
            t=inside
        return t
    t=strip_outer(tokens)
    if len(t)==2 and all(NAME.fullmatch(x) for x in t):gold=tuple(t)
    elif len(t)==5 and t[1]=='(' and t[-1]==')' and all(NAME.fullmatch(t[i]) for i in (0,2,3)):
        gold=(t[0],t[2],t[3])
    else:return
    return gold,chains,len(Outer),len(props)
def audit(p):
    check_source(p);agg={}; proof_files={}; proof_initial={};hits={}
    for tag,rows in select(p,EXPECTED):
        c=Counter();files=set();seen=set();found=set()
        for n,f,t,_ in valid(rows):
            files.add(f)
            if not t or not isinstance(t[-1].get('state_after'),str) or norm(t[-1]['state_after'])!='no goals':continue
            if not isinstance(t[0].get('state_before'),str) or not isinstance(t[-1].get('state_before'),str):continue
            if not isinstance(t[-1].get('tactic'),str):continue
            k=hashtext(alpha(t[-1]['state_before']))
            seen.add(k)
            item=certify(t[-1]['state_before'],t[-1]['tactic'])
            if item is None:continue
            gold,chains,options,props=item
            if not chains:continue
            c['local_chain_possible']+=1
            if gold not in chains:
                c['reference_not_same_fragment']+=1;continue
            c['author_chain_validated']+=1
            c['two_arrows']+=int(len(gold)==3)
            c['unique_solution_by_type']+=int(len(chains)==1)
            c['competing_outer_function']+=int(options>=2)
            if not connected(t) or len(t)<2:continue
            c['inside_contiguous_multistep_proof']+=1
            if len(chains)==1 and options>=2:
                c['matched_binding_not_just_goal']+=1
                found.add((n,f,k,len(gold)))
        agg[tag]=dict(c);proof_files[tag]=files;proof_initial[tag]=seen;hits[tag]=found
    strict={(n,f,k,l) for n,f,k,l in hits['val'] if f not in proof_files['train'] and k not in proof_initial['train']}
    return dict(counts=agg,fit_candidate_roots=len({k for _,_,k,_ in hits['train']}),
      held_disjoint_candidate_roots=len({k for _,_,k,_ in strict}),held_disjoint_candidate_files=len({f for _,f,_,_ in strict}),
      held_seal=hashtext(repr(sorted(strict))),fit_admitted=False,input_sha256=digest(p),
      scope_note='restricted local propositional chains only; benchmark test never read, no Lean execution')
def check():
    s='A B C D : Prop\nf : B → C\ng : A → B\nz : D → C\nh : A\n⊢ C'
    assert certify(s,'exact f (g h)')==(('f','g','h'),{('f','g','h')},2,4)
    assert certify(s.replace('h : A','h : D'),'exact f (g h)')[1]=={('z','h')}
    assert certify(s.replace('⊢ C','p : C\n⊢ C'),'exact f (g h)') is None
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,audit(a.source))
