"""Audit exact requested output binding across two Alg514 annotations."""
import argparse, ast, json, re
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from audit_kushman_literal_system_v253 import MIT, SHA, PREFIX, canon
from audit_draw_affine_scope_v207 import alignment, affine, parse, solve
from experiment_queue import atomic

WORD = re.compile(r'[a-z]+|\d+(?:\.\d+)?')
PART = re.compile(r'[a-z_]\w*|\d+(?:\.\d+)?')
STOP = set('a an the of in on for to much many long how is does do are find what and be at per number price total time length value amount weight cost distance speed'.split())
def original(equations):
    names = list(dict.fromkeys(n for eq in equations for n in PART.findall(eq.lower()) if n[0].isalpha() or n[0]=='_'))
    if len(names)!=2 or len(equations)!=2:
        raise ValueError('arity')
    labels=dict(zip(names,['m','n'])); val={}
    def token(m):
        t=m[0]
        if t in labels:return labels[t]
        if len(val)>=26:raise ValueError('literal count')
        k='pa'+chr(97+len(val));val[k]=Fraction(t);return k
    eqs=[parse(PART.sub(token,e.lower())) for e in equations]
    return names, solve(eqs,val), rows(eqs,val)

def rows(eqs,val):
    return [tuple(a-b for a,b in zip(affine(l,val),affine(r,val))) for l,r in eqs]

def normalize(r):
    pivot=next((x for x in r if x),None)
    if pivot is None:raise ValueError('zero equation')
    return tuple(x/pivot for x in r)

def lex(s):
    def stem(x):
        return x[:-1] if len(x)>4 and x.endswith('s') and not x.endswith(('ss','us')) else x
    return {stem(t) for t in WORD.findall(s.lower()) if t not in STOP}

def asked_tail(s):
    chunks=re.split(r'(?<!\d)\.\s+|[!?]\s*|\.(?!\d)\s+',s.strip().lower().strip(' .!?'))
    matches=[x for x in chunks if re.search(r'\b(?:how|what|which|find|determine|calculate)\b',x)]
    if len(matches)!=1:raise ValueError('ambiguous question boundary')
    return matches[0]

def audit(path,mit):
    assert sha256(path.read_bytes()).hexdigest()==SHA and sha256(mit.read_bytes()).hexdigest()==MIT
    x={r['iIndex']:r for r in json.loads(mit.read_bytes(),parse_float=Decimal)}
    with ZipFile(path) as z:
        y=json.loads(z.read(PREFIX+'kushman.json'),parse_float=Decimal)
        folds={int(i):k for k in range(5) for i in z.read(PREFIX+f'kushman-fold-{k}.txt').split()}
        exclusion={canon(r['sQuestion']) for f in ('draw.json','dolphin_t2_final.json') for r in json.loads(z.read(PREFIX+f))}
    assert len(x)==len(y)==len(folds)==514
    metrics={k:Counter() for k in range(5)}
    sealed=[]; seen=set()
    for r in y:
        ix=r['iIndex']; old=x[ix]; c=metrics[folds[ix]]; q=canon(old['sQuestion'])
        a=list(map(Fraction,old['lSolutions'])); b=sorted(map(Fraction,r['lSolutions']))
        if len(a)!=1 or len(b)!=2:continue
        c['single_to_two']+=1
        if q!=canon(r['sQuestion']) or q in exclusion or q in seen:continue
        seen.add(q);c['joined_unique']+=1
        try:
            names,out,orig=original(old['lEquations'])
            val=alignment(r); eqs=[parse(e) for e in r['Template']]
            new=rows(eqs,val)
            if sorted(out)!=b or sorted(solve(eqs,val))!=b or len(set(out))!=2 or a[0] not in out:continue
            c['exact_value_unique_projection']+=1
            o=sorted(map(normalize,orig)); n=sorted(map(normalize,new))
            same=o==n
            swapped=o==sorted(normalize((v,u,w)) for u,v,w in new)
            if same==swapped:continue
            c['exact_equation_role_correspondence']+=1
            target=out.index(a[0]); c['gold_is_lower']+=int(a[0]==min(out));c['gold_first_variable_mention']+=int(target==0)
            try: key=lex(asked_tail(old['sQuestion']))
            except ValueError: key=set()
            overlap=[len(key&lex(name)) for name in names]
            if overlap[0]!=overlap[1]:
                c['asked_word_rule_covered']+=1
                c['asked_word_rule_exact']+=int(overlap[target]>overlap[1-target])
            # Balanced weights control magnitude only; not a new held benchmark.
            sealed.append((folds[ix],sha256(q.encode()).hexdigest(),target,same,a[0]==min(out),tuple(overlap)))
        except (SyntaxError,ValueError,TypeError,KeyError,ZeroDivisionError):continue
    return dict(fold_counts={str(k):dict(c) for k,c in metrics.items()},
        seal=sha256(repr(sorted(sealed)).encode()).hexdigest(), independent_held=False,
        fit_admitted=False, source_checksums=[MIT,SHA])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','mit','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=[1],required=True)
    a=p.parse_args()
    assert asked_tail('The rate was 1.5 units. How many were sold?')=='how many were sold'
    e=['5*child_tickets+12*adult_tickets=519','child_tickets+adult_tickets=80']
    assert original(e)[:2]==(['child_tickets','adult_tickets'],[Fraction(63),Fraction(17)])
    atomic(a.out,audit(a.source,a.mit))
