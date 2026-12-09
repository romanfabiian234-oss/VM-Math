"""Controlled natural-language implication surface replay; not a full proof verifier."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import md5
from pathlib import Path
from audit_naturalproofs_anchors_v289 import PIN,WIKI,STACKS,SENT,texts
from audit_leandojo_substitution_v288 import parse,unify,atoms
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
M=r'\$([^$]{1,100})\$'
COND=re.compile(r'\s*(?:[=:]+\s*)?if\s+'+M+r'\s*,?\s*then\s+'+M+r'\s*[.!]?\s*',re.I)
STEP=re.compile(r'\b(?:from|since|given)\s+'+M+r'\s*(?:[,;]\s*|\s+)(?:it\s+follows\s+that|we\s+(?:have|get|obtain)|thus|therefore|so|hence)\s+'+M+r'\s*[.!]?\s*',re.I)
ID=re.compile(r'^[A-Za-z]$')
MACROS={r'\leq':'≤',r'\le':'≤',r'\geq':'≥',r'\ge':'≥',r'\neq':'≠',r'\ne':'≠',
        r'\notin':'∉',r'\in':'∈',r'\mid':'∣',r'\subseteq':'⊆',r'\cdot':'*',r'\times':'*',r'\left':'',r'\right':''}
RX=re.compile(r'\\[A-Za-z]+')
ROOT={'=','≠','≤','<','≥','>','∈','∉','⊆','∣'}
def norm(s):
    return re.sub(r'\s+',' ',s).strip()
def term(x):
    x=RX.sub(lambda m:MACROS.get(m[0],m[0]),x)
    if '\\' in x or '{' in x or '}' in x or '^' in x or '_' in x:raise ValueError('unsupported math')
    a=parse(x)
    if not isinstance(a,tuple) or a[0] not in ROOT:raise ValueError('single relation required')
    # Bare letters are the only unifiable atoms. Do not infer function/call semantics from juxtaposition.
    def contains(t):
        return isinstance(t,tuple) and (t[0]=='@' or any(contains(k) for k in t[1:]))
    if contains(a):raise ValueError('function application outside scope')
    return a
def proposition(s):
    m=COND.fullmatch(norm(s))
    if not m:return
    try:a,b=map(term,m.groups())
    except ValueError:return
    if a==b:return
    v={x for x in (atoms(a)|atoms(b)) if ID.fullmatch(x)}
    if not v or not (atoms(b)&v)<=atoms(a):return
    return a,b,v
def cert(p,q):
    ant,cons,v=p
    before,after=q
    if before==after:return False
    d={}
    if not unify(ant,before,v,d):return False
    if not (atoms(cons)&v)<=d.keys():return False
    return unify(cons,after,v,d)
def proofstep(s):
    m=STEP.fullmatch(norm(s))
    if not m:return
    try:return tuple(map(term,m.groups()))
    except ValueError:return
def evaluate(p):
    with p.open('rb') as f:
        h=md5(usedforsecurity=False)
        for z in iter(lambda:f.read(1<<20),b''):h.update(z)
    if h.hexdigest()!=PIN[p.name]:raise ValueError('publisher checksum')
    with p.open() as f:d=json.load(f)
    records={x['id']:x for x in d['dataset']['theorems']};sp=d['splits']['train'];props={}; seen=set()
    rx=WIKI if p.name=='proofwiki.json' else STACKS
    for i in set(sp['ref_ids'])&set(records):
        q=proposition(rx.sub('',texts(records[i])))
        if q:props[i]=q
    cnt=Counter(); good=set()
    for i,j in sp['examples']:
        if (i,j) in seen:continue
        seen.add((i,j));cnt['train proof']+=1
        x=records[i]; proof=x['proofs'][j]
        aliases=defaultdict(set)
        r,idx=proof.get('refs',[]),proof.get('ref_ids',[])
        if len(r)!=len(idx):continue
        for a,k in zip(r,idx):
            if k in props:aliases[a.strip()].add(k)
        if not aliases:continue
        cnt['proof cites scoped conditional']+=1
        for line in SENT.split(texts(proof)):
            ms=list(rx.finditer(line))
            if len(ms)!=1 or len(aliases.get(ms[0][1].strip(),()))!=1:continue
            k=next(iter(aliases[ms[0][1].strip()]))
            if k==i or k in x.get('ref_ids',[]):continue
            cnt['uniquely anchored conditional occurrence']+=1
            q=proofstep(rx.sub(' ',line))
            if not q:continue
            cnt['proof sentence expresses both obligations']+=1
            if cert(props[k],q):
                cnt['shared substitution verified']+=1;good.add(i)
            cnt['reversed also verified']+=int(cert(props[k],q[::-1]))
    return dict(counts=dict(cnt),scoped_reference_conditionals=len(props),verified_roots=len(good),sha256=digest(p))
def audit(root):
    return dict(sources={f:evaluate(root/f) for f in PIN},fit_admitted=False,
       scope='only explicitly scoped textbook if-then statement and both locally stated relation clauses; syntax not proof validity')
def check():
    a=proposition(r'If $a\leq b$, then $a+1\leq b+1$.')
    assert a is not None
    assert cert(a,proofstep(r'Since $x\leq y$, we have $x+1\leq y+1$.'))
    assert not cert(a,proofstep(r'Since $x\leq y$, we have $y+1\leq x+1$.'))
    assert not proposition(r'If $a<b$, then $x<b$.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
