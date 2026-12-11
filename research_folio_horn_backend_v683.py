"""Compile admitted monadic FOLIO forms to Horn, preserving constraints and source deletions."""
import argparse
from collections import Counter,deque
import json
from pathlib import Path
from sympy import And, Or, Not, Symbol, to_cnf, true, false
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import VALID, LICENSE, content, facts
from research_folio_exact_monadic_v563 import parse, independent, polarity, tosym, args, preds


def compile_rows(rows):
    # No equality, functions or mixed quantified constants in the parser's scope.
    names=sorted(set.union(set(),*(args(f) for q,v,f in rows if q is None)))
    witnesses={i:len(names)+j for j,i in enumerate(i for i,(q,_,_) in enumerate(rows) if q=='∃')}
    n=max(1,len(names)+len(witnesses))
    m={k:i for i,k in enumerate(names)}
    symbols={}; clauses=[]
    def atom(pred,place):
        return symbols.setdefault((pred,place),Symbol(f'{pred}:{place}'))
    for origin,(q,v,f) in enumerate(rows):
        if len(preds(f))>8:
            return None
        places=range(n) if q=='∀' else [witnesses[origin]] if q=='∃' else [None]
        for j in places:
            expr=tosym(f,lambda p,x:atom(p,m[x] if j is None else j))
            if len(expr.free_symbols)>8:
                return None
            z=to_cnf(expr,simplify=True)
            for term in z.args if z.func is And else (z,):
                if term==true:
                    continue
                if term==false:
                    clauses.append(((),None,origin));continue
                one=term.args if term.func is Or else (term,)
                pos={x for x in one if isinstance(x,Symbol)}
                neg={x.args[0] for x in one if x.func is Not and isinstance(x.args[0],Symbol)}
                if len(pos)+len(neg)!=len(one):
                    return None
                if pos&neg:
                    continue
                if len(pos)>1:
                    return None
                clauses.append((tuple(neg),next(iter(pos),None),origin))
    return clauses


def conflicts(clauses,count,drop_query=False):
    # Bits 0..count-1 remove the original premise with that index; last is full.
    universe=(1<<(count+1))-1
    edges={}
    for i,(pre,h,origin) in enumerate(clauses):
        for a in pre:
            edges.setdefault(a,[]).append(i)
    allowed=[universe^(1<<i) if i<count else universe for pre,h,i in clauses]
    have={};queue=deque(range(len(clauses)));scheduled=set(queue)
    while queue:
        k=queue.popleft();scheduled.remove(k)
        pre,h,origin=clauses[k]
        v=allowed[k]
        for a in pre:
            v&=have.get(a,0)
        old=have.get(h,0)
        if v&~old:
            have[h]=old|v
            for i in edges.get(h,()):
                if i not in scheduled:
                    queue.append(i);scheduled.add(i)
    return have.get(None,0)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    content(a.source/'validation.jsonl',VALID);content(a.source/'LICENSE',LICENSE)
    c=Counter();rts=set()
    for line in (a.source/'validation.jsonl').read_text().splitlines():
        r=json.loads(line);c['rows']+=1
        if len(r['premises'])!=len(r['premises-FOL']):
            continue
        try:
            fs=tuple(parse(s) for s in r['premises-FOL']); q=parse(r['conclusion-FOL'])
        except ValueError:
            continue
        c['exact_monadic_admitted']+=1
        n=len(fs);bank={}
        for key,query in [('premises',()),('query',(q,)),('negated_query',(polarity(q,True),))]:
            batch=compile_rows(fs+query)
            if batch is None:
                continue
            bits=conflicts(batch,n)
            bank[key]=bits
            c[key+'_horn_batches']+=1
            for i in range(n+1):
                sample=fs[:i]+fs[i+1:] if i<n else fs
                witness=independent(sample+query)
                if witness is not None:
                    assert bool(bits&(1<<i))==(not witness)
                    c['independent_sat_agreement']+=1
                else:
                    c['independent_oracle_abstained']+=1
        if len(bank)!=3:
            c['partially_or_not_admitted']+=1;continue
        c['fully_admitted']+=1;rts.add(facts(r))
        for i in range(n+1):
            absent={k:bool(x&(1<<i)) for k,x in bank.items()}
            assert absent['premises']==(absent['query'] and absent['negated_query'])
            label='inconsistent' if absent['premises'] else 'False' if absent['query'] else 'True' if absent['negated_query'] else 'Uncertain'
            if i==n:
                c['original_'+label]+=1
                c['original_published_label_match']+=label==r['label']
            else:
                c['removal_'+label]+=1
    atomic(a.out,dict(route='real_monadic_horn_batched_constraints',counts=dict(c),full_story_roots=len(rts),
        scope='Finite monadic function/equality-free formulas only, pure Horn CNF detected after bounded simplification. Query, negated query and inconsistent premises checked separately. No source examples exported.'))
if __name__=='__main__':main()
