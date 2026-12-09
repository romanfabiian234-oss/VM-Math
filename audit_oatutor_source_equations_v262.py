"""Check tutor-authored algebra equations against literal question and target labels."""
import argparse,ast,json,os,re,subprocess
from collections import Counter,defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from audit_draw_affine_scope_v207 import affine, parse, solve
from audit_kushman_literal_system_v253 import canon
from experiment_queue import atomic

PIN='08f78290f61aac08b008d8b3d9445b1d8ae3f188'
FAMILIES='ae39497systems|a9790f0System|ac561a1systems|a381217systemeq|ab8b840systems|aff0960mixture|ad3a8eeSolveMixture'
ALLOW=re.compile(r'content-pool/('+FAMILIES+r')\d+/[\w/]+\.json')
EQ=re.compile(r'\$\$([^$\n]+)\$\$')
LABEL=re.compile(r'((?:[+-]?\d+(?:\.\d+)?[a-z]){2})')
NUMBER=re.compile(r'(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?')
def git(root,*a,input=None):
    return subprocess.run(['git','-C',str(root),*a],env={**os.environ,'GIT_NO_LAZY_FETCH':'1'},input=input,stdout=subprocess.PIPE,check=True).stdout
def read_tree(root):
    assert git(root,'rev-parse','HEAD').decode().strip()==PIN
    manifest={}
    for row in git(root,'ls-tree','-r',PIN,'content-pool').decode().splitlines():
        meta,q=row.split('\t',1)
        if ALLOW.fullmatch(q):
            mode,kind,oid=meta.split();assert (mode,kind)==('100644','blob')
            manifest[q]=oid
    a=list(dict.fromkeys(manifest.values()))
    b=git(root,'cat-file','--batch',input=('\n'.join(a)+'\n').encode())
    offset=0; data={}
    for oid in a:
        end=b.index(b'\n',offset);s,kind,l=b[offset:end].decode().split()
        assert s==oid and kind=='blob'
        n=int(l);start=end+1;data[oid]=json.loads(b[start:start+n]);offset=start+n+1
    assert len(manifest)==520
    return {q:data[v] for q,v in manifest.items()},sha256(repr(sorted(manifest.items())).encode()).hexdigest()
def safe(e,names):
    e=e.replace('−','-').replace('\\left','').replace('\\right','').replace(' ','').replace(',','')
    if not re.fullmatch('[a-z0-9+*/()=.-]{3,70}',e) or set(re.findall('[a-z]',e))-set(names):raise ValueError('symbol')
    e=re.sub(r'(?<=[0-9)])(?=[a-z(])','*',e);v={}
    def sub(m):
        t=m[0]
        if t.isalpha():return 'mn'[names.index(t)]
        if len(v)>=15:raise ValueError('literal length')
        key='pa'+chr(97+len(v));v[key]=Fraction(t);return key
    eq=parse(re.sub(r'[a-z]|\d+(?:\.\d+)?',sub,e))
    l,r=eq
    row=tuple(a-b for a,b in zip(affine(l,v),affine(r,v)))
    p=next((x for x in row if x),None)
    if p is None:raise ValueError('zero')
    return (eq,v,tuple(x/p for x in row))
def exact_pair(e1,e2,labels,values):
    rows={}
    for e in set(e1+e2):
        try:
            eq,v,row=safe(e,labels)
        except (ValueError,KeyError,SyntaxError,ZeroDivisionError):continue
        if all(x==0 for x in row[:2]) or not set(v.values())-set([0,1]) or set(v.values())-values-set([0,1]):continue
        rows[row]=True
    return list(combinations(sorted(rows),2))
def audit(root):
    d,seal=read_tree(root);ct=Counter();families=defaultdict(Counter);verified=[]
    for p,r in d.items():
        tok=p.split('/')
        if len(tok)!=3 or tok[-1]!=tok[-2]+'.json':continue
        key=tok[1];family=re.sub(r'\d+$','',key); c=families[family]
        ct['roots']+=1;c['roots']+=1
        prefix=f'content-pool/{key}/steps/'
        s=[(path,s) for path,s in d.items() if path.startswith(prefix) and path.count('/')==4]
        if len(s)!=1:c['not_single_step_record']+=1;continue
        path,s=s[0];answers=s.get('stepAnswer',[])
        q=str(s.get('stepTitle',''))+' '+str(s.get('stepBody',''));q=q.split('(Answer in the form')[0].split('(enter the')[0]
        if len(re.findall(r'\b[a-zA-Z]{2,}\b',q))>=12:c['natural_surface_count']+=1
        else:continue
        step=s.get('id',''); hints=d.get(path.rsplit('/',1)[0]+f'/tutoring/{step}DefaultPathway.json',[])
        if hints:c['worked_pathway']+=1
        e1=[e for h in hints for e in EQ.findall(str(h.get('text',''))) if e.count('=')==1]
        e2=[e for h in hints for z in h.get('hintAnswer',[]) if isinstance(z,str) for e in EQ.findall(z) if e.count('=')==1]
        if e1 or e2:c['affine_candidate_text']+=1
        # Reject ordered answers that only label position, and placeholder inputs or mutable parameters.
        if len(answers)!=1 or not isinstance(answers[0],str) or not LABEL.fullmatch(answers[0]) or r.get('variabilization') or s.get('variabilization'):continue
        entries=re.findall(r'([+-]?\d+(?:\.\d+)?)([a-z])',answers[0])
        labels=[k for x,k in entries]
        vals=[Fraction(x) for x,k in entries]
        if len(set(labels))!=2 or len(set(vals))!=2:continue
        c['explicit_distinct_variable_labels']+=1
        nums={Fraction(n.replace(',','')) for n in NUMBER.findall(q)}
        pairs=[]
        for (a,b,c0),(d0,e,f) in exact_pair(e1,e2,labels,nums):
            det=a*e-b*d0
            if not det:continue
            c['candidate_independent_equation_pairs']+=1
            if [(b*f-c0*e)/det,(c0*d0-a*f)/det]!=vals:continue
            pairs.append(((a,b,c0),(d0,e,f)))
        if not pairs:continue
        c['verified_labeled_output_and_plan']+=1
        k=canon(q)
        verified.append((family,sha256(k.encode()).hexdigest(),sha256(re.sub(r'\d+(?:\.\d+)?','#',k).encode()).hexdigest()))
    return dict(source=PIN,blob_manifest=seal,roots=ct['roots'],family_counts={k:dict(v) for k,v in families.items()},
                exact_labeled=len(verified),unique_question=len({r[1] for r in verified}),masked_question_roots=len({r[2] for r in verified}),
                verified_families=len({r[0] for r in verified}),fit_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('out','repo'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    assert safe('11a+8c=1302',['a','c'])[2]==(Fraction(1),Fraction(8,11),Fraction(-1302,11))
    atomic(a.out,audit(a.repo))
