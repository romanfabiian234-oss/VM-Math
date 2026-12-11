"""Exact satisfiability audit of a strictly admitted public monadic FOL slice."""
import argparse,itertools,json,re
from collections import Counter
from pathlib import Path
from sympy import And,Or,Not,Xor,Implies,Equivalent,Symbol
from sympy.logic.inference import satisfiable
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import VALID,content,facts

TOK=re.compile(r"\s*([∀∃¬∧∨⊕→↔⟷().,]|[^\W\d]\w*(?:['’]\w+)*)",re.UNICODE)
ORDER={'↔':1,'⟷':1,'→':2,'∨':3,'⊕':3,'∧':4}
def parse(txt):
    x=txt.strip();items=[];i=0
    while i<len(x):
        m=TOK.match(x,i)
        if m is None:raise ValueError('unsupported token')
        items.append(m[1]);i=m.end()
    q=None;v=None
    if items and items[0] in ('∀','∃'):
        if len(items)<4:raise ValueError('quantifier')
        q,v,*items=items
        if items[0]=='.':items=items[1:]
        # Without explicit parentheses, only an atom/negation is admitted.
        if items[0]!='(' and any(w in ORDER for w in items):raise ValueError('unparenthesized scope')
    step=0
    def take(k=None):
        nonlocal step
        if step>=len(items):raise ValueError('unexpected end')
        c=items[step];step+=1
        if k is not None and k!=c:raise ValueError('invalid formula')
        return c
    def expr(minp=0):
        h=take()
        if h=='(':
            z=expr();take(')')
        elif h=='¬': z=(h,expr(5))
        elif h[0].isalpha() or h[0]=='_':
            take('(');a=take()
            if not(a[0].isalpha() or a[0]=='_'):raise ValueError('invalid name')
            take(')');z=('atom',h,a)
        else:raise ValueError('unsupported formula')
        # Mixed same precedence not admitted unless explicit parentheses wrap it.
        operators=set()
        while step<len(items) and ORDER.get(items[step],-1)>=minp:
            op=take();operators.add(op)
            if len(operators&{'∨','⊕'})>1:raise ValueError('ambiguous connectives')
            # implication is right-associative
            z=(op,z,expr(ORDER[op]+(op!='→')))
        return z
    # The quantified body must occupy its explicit outer bracket pair.
    if v is not None and items[0]=='(':
        n=0
        for j,w in enumerate(items):
            n+=(w=='(')-(w==')')
            if n==0:
                if j!=len(items)-1:raise ValueError('scope ends before formula')
                break
    e=expr()
    if step!=len(items):raise ValueError('trailing tokens')
    if v is not None and args(e)!={v}:raise ValueError('quantifier mixed constants or extra variables')
    if v is None and args(e)&set('xyzuvw'):raise ValueError('free variable')
    return q,v,e

def args(e):
    if e[0]=='atom':return {e[2]}
    return set.union(*(args(x) for x in e[1:]))
def preds(e):
    if e[0]=='atom':return {e[1]}
    return set.union(*(preds(x) for x in e[1:]))

OPS={'¬':Not,'∧':And,'∨':Or,'⊕':Xor,'→':Implies,'↔':Equivalent,'⟷':Equivalent}
def tosym(e,atom):
    if e[0]=='atom':return atom(*e[1:])
    return OPS[e[0]](*(tosym(x,atom) for x in e[1:]))
def boolval(e,atom):
    y=e[0]
    if y=='atom':return atom(*e[1:])
    if y=='¬':return not boolval(e[1],atom)
    a,b=[boolval(x,atom) for x in e[1:]]
    if y=='∧':return a and b
    if y=='∨':return a or b
    if y=='⊕':return a!=b
    if y=='→':return not a or b
    return a==b

def polarity(item,negative=False):
    q,v,e=item
    return (('∀' if q=='∃' else '∃' if q=='∀' else None),v,('¬',e)) if negative else item
def constants(Q):
    return sorted({a for q,v,e in Q for a in args(e) if a!=v})
def solve(Q):
    const=constants(Q);n=max(1,len(const)+sum(q=='∃' for q,_,_ in Q));M={u:i for i,u in enumerate(const)}
    e=[]
    for q,v,F in Q:
        if q is None:e.append(tosym(F,lambda p,t:Symbol(f'{M[t]}:{p}')))
        else:
            cols=[tosym(F,lambda p,t:Symbol(f'{i}:{p}')) for i in range(n)]
            e.append((And if q=='∀' else Or)(*cols))
    ans=satisfiable(And(*e),algorithm='dpll2')
    if ans is False:return False
    for q,v,F in Q:
        if q is None:assert boolval(F,lambda p,t:bool(ans.get(Symbol(f'{M[t]}:{p}'),False)))
        else:
            cols=[boolval(F,lambda p,t:bool(ans.get(Symbol(f'{i}:{p}'),False))) for i in range(n)]
            assert (all if q=='∀' else any)(cols)
    return True

def independent(Q):
    Ps=sorted({p for _,_,f in Q for p in preds(f)})
    if len(Ps)>11:return None
    I={p:i for i,p in enumerate(Ps)}
    def ev(mask,e):return boolval(e,lambda p,a:bool(mask>>I[p]&1))
    types=[t for t in range(1<<len(Ps)) if all(ev(t,e) for q,v,e in Q if q=='∀')]
    if not types or any(not any(ev(t,e) for t in types) for q,v,e in Q if q=='∃'):return False
    ground=[e for q,v,e in Q if q is None]
    cs=constants(Q)
    D={j:[t for t in types if all(ev(t,e) for e in ground if args(e)=={j})] for j in cs}
    if any(not x for x in D.values()):return False
    mixed=[e for e in ground if len(args(e))>1]
    active=sorted(set().union(*(args(e) for e in mixed)))
    size=1
    for j in active:size*=len(D[j])
    if size>200000:return None
    for v in itertools.product(*(D[j] for j in active)):
        M=dict(zip(active,v))
        if all(boolval(e,lambda p,a:bool(M[a]>>I[p]&1)) for e in mixed):return True
    return False

def main():
    P=argparse.ArgumentParser();P.add_argument('--threads',type=int,required=True);P.add_argument('--out',type=Path,required=True);P.add_argument('--source',type=Path,required=True);a=P.parse_args()
    content(a.source,VALID);C=Counter();admitted=set();mis=set();markers=[]
    for r in map(json.loads,a.source.read_text().splitlines()):
        C['rows']+=1
        if len(r['premises'])!=len(r['premises-FOL']):
            C['excluded_parallel_count_mismatch']+=1;continue
        try:H=parse(r['conclusion-FOL']);F=[parse(v) for v in r['premises-FOL']]
        except ValueError as e:C['excluded_unsupported_or_ambiguous']+=1;continue
        C['admitted_rows']+=1;key=facts(r);admitted.add(key)
        s=[]
        for extra in [[],[H],[polarity(H,True)]]:
            s0=solve(F+extra);ind=independent(F+extra)
            if ind is not None:
                C['independent_sat_crosschecks']+=1;assert ind==s0
            s.append(s0)
        w,x,y=s
        assert w==(x or y)
        if not w:C['inconsistent_premises']+=1;continue
        label='Uncertain' if x and y else 'True' if x else 'False'
        C['formal_matches_source_label']+=label==r['label']
        if label!=r['label']:
            C['formal_mismatches_source_label']+=1
            C['pair_'+r['label']+'_to_'+label]+=1;mis.add(key)
            markers.append(dict(id=__import__('hashlib').sha256((r['conclusion']+'\n'+'\n'.join(sorted(key))).encode()).hexdigest()[:16],formal=label,release_label=r['label']))
    atomic(a.out,dict(route='exact_expert_monadic_entailment',counts=C,admitted_story_roots=len(admitted),disagreement_story_roots=len(mis),private_candidate_markers=markers,
      limits='FOLIO v0.0 validation; one bound variable per quantified sentence and only unary function-free predicates, quantified bodies contain only that variable, exact visible text/formula alignment count. Formal annotations may mistranslate original text. Absent/contradictory premises and unsupported rows are not relabeled. No training.'))
if __name__=='__main__':main()
