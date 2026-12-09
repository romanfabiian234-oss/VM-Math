"""Strict partial first-order replay. Neither parsing Lean binaries nor proving type-correctness."""
import argparse,re
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from audit_leandojo_chronology_v287 import one,obligation,skeleton
from audit_leandojo_exports_v281 import check_source,hashtext
from audit_leandojo_premise_provenance_v284 import candidate,proof_goal,corpus
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
OLD='19b9a31968229d5bae4b959be9351d92740643d16a58c7f58f6d82795b8a98a4'
NEW='04ea2a858977db32d53ccdf7b51f0a5e0d505418d57d96c945914ff75886228c'
SEAL='6c1b0b9dcf02c1545dd478ad9b6e7925b3b855aea64095e4a6ee38751dcdbec4'
IDENT=r'[^\W\d][\w\u2070-\u209f\u1d2c-\u1dff]*[\'✝]*(?:\.[^\W\d][\w\u2070-\u209f]*[\'✝]*)*'
IA=re.compile(IDENT)
OPS={'→':1,'↔':2,'∨':3,'∧':4,'=':5,'≠':5,'≤':5,'<':5,'≥':5,'>':5,'∈':5,'∉':5,'⊆':5,'∣':5,
     '+':6,'-':6,'∪':6,'*':7,'/':7,'∩':7,'•':7,'^':8}
L=re.compile(r'\s*('+IDENT+r'|\d+|[()→↔∨∧=≠≤<≥>∈∉⊆∣+\-∪*/∩•^¬])')
REL=set(OPS)-{'+','-','∪','*','/','∩','•','^'}
ATOMIC_TYPES={'Nat','Int','Rat','Real','Prop','ℕ','ℤ','ℚ','ℝ','Type','Sort'}
PAIR={'(':')','{':'}','[':']'}
def tokenize(s):
    s=s.strip();i=0;out=[]
    while i<len(s):
        m=L.match(s,i)
        if not m or len(out)>=140:raise ValueError('unsupported term')
        out.append(m[1]);i=m.end()
    return out
def parse(s):
    t=tokenize(s);i=0
    def expr(rank=0,depth=0):
        if depth>35:raise ValueError('expression depth')
        nonlocal i
        if i>=len(t):raise ValueError('empty expression')
        op=t[i];i+=1
        if op=='(':
            p=expr(0,depth+1)
            if i>=len(t) or t[i]!=')':raise ValueError('parentheses')
            i+=1
        elif op in ('¬','-'):
            p=(op,expr(8,depth+1))
        elif IA.fullmatch(op) or op.isdecimal():
            if op in {'fun','let','by','match','if','then','else','in','forall'}:raise ValueError('dependent term')
            p=op
        else:raise ValueError('operator position')
        while i<len(t):
            op=t[i]
            if op==')':break
            if op in OPS:
                r=OPS[op]
                if r<rank:break
                i+=1;q=expr(r+(op not in ('→','↔','^')),depth+1);p=(op,p,q)
            else:
                if rank>9:break
                q=expr(10,depth+1);p=('@',p,q)
        return p
    x=expr()
    if i!=len(t):raise ValueError('partial term')
    return x
def atoms(x):
    if isinstance(x,str):return {x}
    return set().union(*(atoms(y) for y in x[1:]))
def binder_chunks(s):
    pairs=[];i=0
    while i<len(s) and s[i] in PAIR:
        stack=[PAIR[s[i]]];start=i;i+=1
        while i<len(s) and stack:
            k=s[i]
            if k in PAIR:stack.append(PAIR[k])
            elif k in PAIR.values():
                if k!=stack.pop():raise ValueError('binder nesting')
            i+=1
        if stack:raise ValueError('binder end')
        pairs.append((s[start],s[start+1:i-1].strip()))
        while i<len(s) and s[i].isspace():i+=1
    if i>=len(s) or s[i]!=':':raise ValueError('no explicit result')
    return pairs,s[i+1:].strip()
def template(s):
    bind,typ=binder_chunks(s)
    variables=set();props=set();types=set(ATOMIC_TYPES);proof=[]
    for mode,chunk in bind:
        if mode=='[':raise ValueError('typeclass not checked')
        if ':' not in chunk:raise ValueError('unnamed hypothesis')
        raw,typdecl=chunk.split(':',1);names=raw.split()
        if not names or any(not IA.fullmatch(n) or n in variables or n in types or n in props for n in names):
            raise ValueError('variable declaration')
        x=parse(typdecl)
        rel=isinstance(x,tuple) and x[0] in REL|{'¬'} or isinstance(x,str) and x in props
        if rel:
            if len(names)!=1:raise ValueError('multiple proof terms')
            if mode!='(':raise ValueError('implicit proposition')
            proof.append((names[0],x))
        elif x=='Prop':
            variables.update(names);props.update(names)
        elif x in ('Type','Sort') or isinstance(x,tuple) and x[0]=='@' and x[1] in ('Type','Sort') and isinstance(x[2],str):
            types.update(names)
        elif isinstance(x,str) and x in types and x not in ('Prop','Type','Sort'):
            variables.update(names)
        else:raise ValueError('unchecked dependent or function binder')
    result=parse(typ)
    if isinstance(result,tuple) and result[0]=='→':
        proof.append(('',result[1]));result=result[2]
    if len(proof)!=1:raise ValueError('not exactly one premise')
    if isinstance(result,tuple) and result[0]=='→':raise ValueError('multi implication')
    h,ante=proof[0]
    if h and h in atoms(result)|atoms(ante):raise ValueError('result depends on proof object')
    if not (atoms(ante)&variables)<=atoms(result):raise ValueError('free premise variable')
    return variables,result,ante
def unify(p,t,v,m):
    if isinstance(p,str):
        if p not in v:return p==t
        if p in m:return m[p]==t
        m[p]=t;return True
    return isinstance(t,tuple) and len(p)==len(t) and p[0]==t[0] and all(unify(a,b,v,m) for a,b in zip(p[1:],t[1:]))
def replay(v,res,ante,before,after):
    m={}
    if before==after:return 'copy'
    if not unify(res,before,v,m):return 'no goal match'
    if not (atoms(ante)&v)<=m.keys():return 'unbound premise'
    return 'both exact' if unify(ante,after,v,m) else 'premise mismatch'

def retrieve(old,new):
    assert digest(old)==OLD and digest(new)==NEW
    names=set();files=set();past=set();roots=set();steps=set()
    for r in one(old):
        names.add(r['full_name']);files.add(r['file_path'])
        for x in r['traced_tactics']:
            a=x.get('annotated_tactic')
            if isinstance(a,list) and len(a)==2 and isinstance(a[1],list):
                past.update(i['full_name'] for i in a[1] if isinstance(i,dict) and i.get('full_name'))
        x=obligation(r)
        if x:roots.add(x[0]);steps.update(k for _,k in x[1])
    rows={}
    for r in one(new):
        n,f=r['full_name'],r['file_path']
        if n in names or f in files:continue
        y=obligation(r)
        if not y or y[0] in roots:continue
        g,bs=y
        if not any(a not in past and k not in steps for a,k in bs):continue
        picked=[]
        for t in r['traced_tactics']:
            c=candidate(t)
            if not c:continue
            sf,lemma,goal=c
            then=proof_goal(t['state_after'])
            if sf==f or lemma in past or not then or skeleton(goal+' § '+then) in steps:continue
            picked.append((sf,lemma,goal,then))
        assert picked
        rows[n,g]=(f,picked)
    assert len(rows)==39 and hashtext(repr(sorted(rows)))==SEAL
    return {k:v for k,v in rows.items() if v[0].startswith('Mathlib/')}

def audit(old,new):
    rows=retrieve(old,new);lib=corpus(new);tot=Counter();fp=Counter();ok=set();taken=set()
    @lru_cache(maxsize=128)
    def files(f):
        i=[f];seen=set()
        while i:
            for g in lib.get(i.pop(),((),{}))[0]:
                if g not in seen:seen.add(g);i.append(g)
        return seen
    for root,(f,ss) in rows.items():
        for sf,n,s,t in ss:
            tot['recorded step']+=1
            if sf not in files(f) or n not in lib.get(sf,((),{}))[1]:
                tot['source not verified']+=1;continue
            tot['decl and import verified']+=1
            sig=lib[sf][1][n]
            try:v,x,y=template(sig)
            except ValueError as e:fp[str(e)]+=1;continue
            try:b,a=parse(s),parse(t)
            except ValueError as e:fp['goal '+str(e)]+=1;continue
            stat=replay(v,x,y,b,a);tot[stat]+=1
            if stat=='both exact':ok.add(root);taken.add(f)
            # Cached post-hoc negative controls, same syntax: reverse observed goals,
            # and substitute before-goal for after-goal. Never mark other proofs invalid.
            tot['swapped goals also match']+=int(replay(v,x,y,a,b)=='both exact')
            tot['same goals accepted']+=int(replay(v,x,y,b,b)=='both exact')
    return dict(chronological_candidates=len(rows),counts=dict(tot),unsupported=dict(fp),validated_roots=len(ok),
       validated_files=len(taken),strict_seal=SEAL,validated_seal=hashtext(repr(sorted(ok))),
       archive_sha256=[OLD,NEW],fit_admitted=False,scope='partial first-order textual obligation replay; no Lean elaboration or proof legality claim')
def check():
    v,c,p=template('(a b : Nat) (h : a = b) : a + 1 = b + 1')
    assert replay(v,c,p,parse('x + 1 = y + 1'),parse('x = y'))=='both exact'
    assert replay(v,c,p,parse('x + 1 = y + 1'),parse('y = x'))=='premise mismatch'
    assert replay(v,c,p,parse('x + 1 = y + 1'),parse('x + 1 = y + 1'))=='copy'
    assert parse('c * b + a = f (b + c)')==('=',('+',('*','c','b'),'a'),('@','f',('+','b','c')))
    for bad in ('(a b : Nat) (h : a = b) : a = 0','[Monoid M] (a b : M) : a * b = b * a','(p q : Prop) : p → q → p'):
        try:template(bad)
        except ValueError:pass
        else:raise AssertionError(bad)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for x in ('old','new','out'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.old,a.new))
