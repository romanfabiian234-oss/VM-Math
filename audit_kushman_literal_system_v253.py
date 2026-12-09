"""Original Alg514 and annotated derivations, strictly joined without execution."""
import argparse,ast,json,re
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
from fractions import Fraction
from decimal import Decimal
from collections import Counter
from audit_draw_affine_scope_v207 import SHA,PREFIX,V,affine,alignment,parse,solve
from experiment_queue import atomic
MIT='557b64d0acd40b5f2fc4aa473d0aca1a045a12fa838ae72b8ff4fd2eb3517500'
def canon(s):
 s=s.casefold()
 s=re.sub(r'(?<=\d),(?=\d{3}\b)','',s)
 return ' '.join(re.findall(r"[a-z]+|\d+(?:\.\d+)?",s))
def original_system(eqs):
 names={x for e in eqs for x in re.findall(r'[a-zA-Z_]\w*',e)}
 if len(names)>2:raise ValueError('arity')
 m=dict(zip(sorted(names),('m','n')));values={}
 def convert(s):
    def replace(x):
        t=x[0]
        if t[0].isalpha() or t[0]=='_':return m[t]
        name='pa'+chr(97+len(values))
        if len(values)>=20:raise ValueError('length')
        values[name]=Fraction(t)
        return name
    return re.sub(r'[a-zA-Z_]\w*|\d+(?:\.\d+)?',replace,s)
 return solve([parse(convert(e.strip().lower())) for e in eqs],values)
def offsets(r,values):
 r0=[z.split() for z in re.split(r"\s+[.!?]\s+",r['sQuestion'].strip())]
 rank={}
 for j,row in enumerate(r0):
    for k,s in enumerate(row):
        txt=s.replace(',','')
        try:rank[j,k]=(Fraction(txt),len(rank))
        except (ValueError,ZeroDivisionError):continue
 byv={}
 for k in r['Alignment']:
    name=k['coeff'];d,ix=rank[k['SentenceId'],k['TokenId']]
    if d!=values[name] or d in byv:raise ValueError('multimap')
    byv[d]=ix
 return byv
def shape(rows,r,val):
 if len(rows)!=2 or len(val)!=4:raise ValueError('layout')
 for i,(a,b,c) in enumerate(rows):
    if a==b==-1:a,b,c=-a,-b,-c
    if a!=1 or b!=1 or c>=0:continue
    da,db,dc=rows[1-i]
    if da<0 and db<0:da,db,dc=-da,-db,-dc
    literals=(-c,da,db,-dc)
    if da==db or min(literals)<=0 or len(set(literals))!=4 or set(literals)!=set(val.values()):continue
    return literals
 raise ValueError('layout')
def build(source,mit):
 b=mit.read_bytes();assert sha256(b).hexdigest()==MIT;assert sha256(source.read_bytes()).hexdigest()==SHA
 combined=json.loads(b,parse_float=Decimal);agree={r['iIndex']:r for r in combined};assert len(agree)==514
 with ZipFile(source) as z:
    entries=json.loads(z.read(PREFIX+'kushman.json'),parse_float=Decimal)
    fold=[set(map(int,z.read(PREFIX+f'kushman-fold-{k}.txt').split())) for k in range(5)]
    exclude={canon(r['sQuestion']) for file in ('draw.json','dolphin_t2_final.json') for r in json.loads(z.read(PREFIX+file))}
 assert sum(map(len,fold))==len(set().union(*fold))==514
 seen=set();by={'train':[],'held':[]};cts={k:Counter() for k in by}
 for r in entries:
    id=r['iIndex']; mode='held' if id in fold[4] else 'train';c=cts[mode];c['source_rows']+=1
    q=canon(r['sQuestion']);orig=agree.get(id)
    if not orig or canon(orig['sQuestion'])!=q:c['original_alignment_missing']+=1;continue
    if q in exclude or q in seen:c['prior_corpus_or_duplicate']+=1;continue
    seen.add(q)
    y=sorted(map(Fraction,r['lSolutions']))
    if y!=sorted(map(Fraction,orig['lSolutions'])):c['gold_disagreement']+=1;continue
    try:
        got=sorted(original_system([x.lower() for x in orig['lEquations']]))
        if got==y:c['original_exact_replay']+=1
        elif len(y)==len(got) and all(abs(e-u)<=Fraction(1,10000) for e,u in zip(y,got)):c['original_near_replay']+=1
        else:continue
    except (KeyError,ValueError,SyntaxError,ZeroDivisionError):continue
    try:
        va=alignment(r);eqs=[parse(x) for x in r['Template']]
        fit=sorted(solve(eqs,va));rows=[tuple(u-v for u,v in zip(affine(x,va),affine(y,va))) for x,y in eqs]
        if fit!=y:continue
        c['physically_anchored_exact_replay']+=1
        n,a,b,total=shape(rows,r,va);pos=offsets(r,va)
        if len(fit)!=2:continue
    except (ValueError,KeyError,TypeError,SyntaxError,ZeroDivisionError):continue
    c['strict_four_role']+=1
    by[mode].append((id,q,[pos[n],*sorted([pos[a],pos[b]]),pos[total]],list(map(str,fit))))
 return dict(admitted=len(by['train'])>=40 and len(by['held'])>=16,counts={k:dict(v) for k,v in cts.items()},seal={k:sha256(json.dumps(v,separators=(',',':')).encode()).hexdigest() for k,v in by.items()}),by
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('source','mit','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=[1]);a=p.parse_args();atomic(a.out,build(a.source,a.mit)[0])
