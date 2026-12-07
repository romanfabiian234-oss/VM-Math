"""Bounded propositional theorem checking for a declared unary English fragment."""
from dataclasses import dataclass
import re

from pronto_horn import ALL,FACT,PLURAL,THAT,Unsupported,atom

@dataclass(frozen=True)
class Result:
    status:str
    reasons:str
    decisions:int


class Cap(RuntimeError):
    pass


def phrase(s,who):
    separators=set(re.findall(r'\b(and|or)\b',s))
    if len(separators)>1 or '(' in s or ')' in s:
        raise Unsupported('mixed connective scope')
    joint=next(iter(separators),'and')
    # The official dialect sometimes gives an Oxford comma listing.
    if ',' in s and not separators:
        raise Unsupported('comma without explicit connective')
    l=[v.strip() for v in re.split(rf'\s*,\s*(?:{joint}\s+)?|\s+{joint}\s+',s)]
    if not 1<=len(l)<=12:
        raise Unsupported('too many terms')
    return joint,tuple(('lit',who,*atom(x)) for x in l)


def ground_clause(s):
    form=[]
    roles=re.split(r' (and|or) (?=[A-Z][a-z]{1,30} is )',s)
    ops=set(roles[1::2])
    if len(ops)>1:
        raise Unsupported('mixed complete-clause scope')
    for sentence in roles[::2]:
        f=FACT.fullmatch(sentence)
        if not f or f['who'] in {'Everything','Something','Nothing','Every','Each','Some','None'}:
            raise Unsupported('unsupported named clause')
        form.append(phrase(f['p'],f['who']))
    return next(iter(ops),'and'),tuple(form)


def negate(x):
    if x[0]=='lit':
        return (*x[:-1],not x[-1])
    return ('and' if x[0]=='or' else 'or'),tuple(negate(y) for y in x[1])


def cnf(form,index,limit=4096):
    if form[0]=='lit':
        key=form[1],form[2]
        a=index.setdefault(key,len(index)+1)
        if a>180:
            raise Cap('variable cap')
        return (frozenset((a if form[3] else -a,)),)
    child=[cnf(x,index,limit) for x in form[1]]
    if form[0]=='and':
        clauses=tuple(c for cs in child for c in cs)
    elif form[0]=='or':
        clauses=(frozenset(),)
        for term in child:
            if len(clauses)*len(term)>limit:
                raise Cap('formula cap')
            clauses=tuple(x|y for x in clauses for y in term if not any(-v in x|y for v in x|y))
    else:
        raise Unsupported('unrecognized operator')
    if len(clauses)>limit:
        raise Cap('formula cap')
    return clauses


def problem(context,query,*,ground_parser=ground_clause):
    if (not isinstance(context,str) or not isinstance(query,str) or len(context)>18_000 or
        not context.endswith('.') or not query.startswith('Prove: ') or not query.endswith('.')):
        raise Unsupported('bad format')
    cases=context[:-1].split('. ')
    if len(cases)>180:
        raise Unsupported('too many premises')
    rules=[]
    ground=[]
    target=ground_parser(query[7:-1])
    for sentence in cases:
        rule=next((m for x in (THAT,ALL,PLURAL) if (m:=x.fullmatch(sentence))),None)
        if rule:
            rules.append((rule['body'],rule['head']))
        else:
            ground.append(ground_parser(sentence))
    def entities(obj):
        if obj[0]=='lit':
            return {obj[1]}
        return set().union(*(entities(y) for y in obj[1]))
    actors=set().union(*(entities(v) for v in (*ground,target)))
    if len(actors)>32:
        raise Cap('entity cap')
    for actor in sorted(actors):
        ground.extend(('or',(negate(phrase(a,actor)),phrase(b,actor))) for a,b in rules)
    index={}
    base=cnf(('and',tuple(ground)),index)
    yes=cnf(target,index)
    no=cnf(negate(target),index)
    return base,yes,no,len(index)


def satisfiable(buffer,budget=10_000):
    steps=0
    def visit(cs):
        nonlocal steps
        while cs:
            steps+=1
            if steps>budget:
                raise Cap('search cap')
            m=min(cs,key=lambda z:(len(z),sorted(z)))
            if not m:
                return False
            if len(m)==1:
                a=next(iter(m))
                cs=tuple(z-{-a} for z in cs if a not in z)
            else:
                a=min(m)
                return any(visit(tuple(z-{-a*s} for z in cs if a*s not in z)) for s in (1,-1))
        return True
    return visit(tuple(buffer)),steps


def prove(context,query,*,budget=10_000,ground_parser=ground_clause):
    try:
        base,yes,no,_=problem(context,query,ground_parser=ground_parser)
        valid,a=satisfiable(base,budget)
        if not valid:
            return Result('inconsistent','no model of the premises',a)
        n,b=satisfiable(base+no,budget)
        if not n:
            return Result('proved','negated conclusion impossible',a+b)
        y,c=satisfiable(base+yes,budget)
        if not y:
            return Result('refuted','conclusion impossible',a+b+c)
        return Result('undetermined','both readings have models',a+b+c)
    except Unsupported as e:
        return Result('unsupported',str(e),0)
    except (Cap,RecursionError) as e:
        return Result('unresolved',str(e),0)
