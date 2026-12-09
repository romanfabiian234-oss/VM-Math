"""Certify only explicit local scalar statements from independent author files."""
import argparse,re
from collections import Counter,defaultdict
from pathlib import Path
from audit_compfiles_source_v321 import PIN,rows,SKIP
from audit_compfiles_exact_v322 import decide,rel
from audit_leandojo_substitution_v288 import binder_chunks,parse,atoms
from audit_metamath_segment_search_v296 import H
from experiment_queue import atomic
HAVE=re.compile(r'(?m)^[ \t]*(?:[·•][ \t]+)?have\s+[A-Za-z][A-Za-z0-9_\']*\s*:\s*([^\n]{1,260}?)\s*:=\s*(?:by\b|[A-Za-z_])')
SHADOW=re.compile(r'\b(?:let|set|intro|rename_i|rintro|rcases|obtain|fun|have)\b([^\n]*)')
def local_lemma(s,proof):
    bs,_=binder_chunks(s)
    vars=set();typ=set();hyp=[]
    for mode,row in bs:
        if ':' not in row:continue
        a,b=row.split(':',1);names=a.split();b=b.strip()
        if not names or any(not x.isascii() or not x.isalpha() for x in names):continue
        if b in ('ℝ','ℚ'):
            if mode!='(' or vars.intersection(names):raise ValueError('scope')
            vars.update(names);typ.add(b);continue
        try:hyp.append(rel(parse(b)))
        except ValueError:pass # remove unsupported chapter conditions
    if not 1<=len(vars)<=5 or len(typ)!=1:raise ValueError('same explicit numeric domain')
    # A strict conservative screen for any possible introduction or binder shadow of an original scalar.
    for q in SHADOW.finditer(proof):
        st=re.split(r'[:=]',q[1],maxsplit=1)[0]
        names=set(re.findall(r'\b[a-zA-Z]+\b',st))
        if vars&names:raise ValueError('possible name shadow')
    v=tuple(sorted(vars))
    for n in HAVE.finditer(proof):
        try:g=rel(parse(n[1]))
        except ValueError:continue
        base=[p for p in hyp if all(x in vars or x.isdecimal() for x in (atoms(p[1])|atoms(p[2])))]
        if not all(x in vars or x.isdecimal() for x in (atoms(g[1])|atoms(g[2]))):continue
        yield v,base,g
def audit(p):
    c=Counter();by=defaultdict(Counter);roots=set();shapes=defaultdict(set)
    for n,f,t,s,proof,at in rows(p):
        if not t&{'Inequality','Algebra'} or f=='imo' or at or SKIP.search(proof):continue
        c['candidate problem roots']+=1
        try:d=list(local_lemma(s,proof))
        except ValueError:c['unsupported binder or shadow']+=1;continue
        if not d:continue
        c['roots with explicit scalar clause']+=1
        for x in d:
            try:y=decide(x)
            except (ValueError,ArithmeticError):c['arithmetic scope abstention']+=1;continue
            c[y]+=1;by[f][y]+=1
            if y!='unknown':
                roots.add(n);shapes[f].add(H(x[2]))
    return dict(scope='self-contained exact proof obligation checks only, root-grouped; no Lean elaboration or claim about enclosing proof',
       counts=dict(c),sources={k:dict(c) for k,c in by.items()},certified_authored_problem_roots=len(roots),
       distinct_certified_clauses={f:len(z) for f,z in shapes.items()},source_sha256=PIN,fit_admitted=False)
def check():
    d=list(local_lemma('(a b : ℝ) (h : a < b) : irrelevant', 'by\n  have hnew : a + 1 < b + 1 := by\n    linarith\n  exact hnew'))
    assert len(d)==1 and decide(d[0])=='affine certificate'
    try:list(local_lemma('(a : ℝ) : invalid', 'by\n let a := 7\n have h : a = 7 := by rfl'))
    except ValueError:pass
    else:raise AssertionError('shadow')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
