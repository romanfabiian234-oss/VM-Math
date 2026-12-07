"""Independent replay of the dataset's formal annotations, never a text parser."""
import re

from proofwriter_owa import Atom,Rule,V

TOKEN=re.compile(r'\s*(?:(?P<open>\()|(?P<close>\))|(?P<arrow>->)|"(?P<word>[A-Za-z +~\-]{1,40})")')
VAR={'someone','something','anyone','anything','they','it'}


def sexp(s):
    if not isinstance(s,str) or not 1<=len(s)<=2048:
        raise ValueError('bounded formal representation required')
    pos=0
    root=[]
    stack=[root]
    text=s.strip()
    while pos<len(text):
        m=TOKEN.match(text,pos)
        if not m:
            raise ValueError('malformed annotation')
        pos=m.end()
        if m['open']:
            x=[]
            stack[-1].append(x)
            stack.append(x)
            if len(stack)>10:
                raise ValueError('annotation exceeds nesting limit')
        elif m['close']:
            if len(stack)==1:
                raise ValueError('unmatched parentheses')
            stack.pop()
        elif m['arrow']:
            stack[-1].append('->')
        else:
            stack[-1].append(m['word'].lower())
    if len(stack)!=1 or len(root)!=1:
        raise ValueError('malformed document')
    return root[0]


def map_term(s):
    return V if s in VAR else s.removeprefix('the ')


def literal(x):
    if not isinstance(x,list) or len(x)!=4 or not all(isinstance(a,str) for a in x) or x[3] not in ('+','-','~'):
        raise ValueError('invalid annotated atom')
    a,r,b,p=x
    if r=='is':
        return Atom(b,(map_term(a),),p=='+')
    # ProofWriter formal names may be leaves like "likes" or "like".
    # These are related by ordinary singular agreement, not learned.
    rel=r[:-1] if r.endswith('s') else r
    return Atom(rel,(map_term(a),map_term(b)),p=='+')


def parse_fact(s):
    return literal(sexp(s))


def parse_rule(s):
    x=sexp(s)
    if not isinstance(x,list) or len(x)!=3 or x[1]!='->' or not isinstance(x[0],list):
        raise ValueError('invalid annotated rule')
    return Rule(tuple(literal(a) for a in x[0]),literal(x[2]))


def closure_ref(facts,rules,queries):
    """Straight least fixed point, distinct from text engine's event worklist."""
    names={x for a in (*facts,*queries) for x in a.args}
    for r in rules:
        names.update(x for a in (*r.body,r.head) for x in a.args if x!=V)
    grounded=[]
    for r in rules:
        targets=names if any(V in a.args for a in (*r.body,r.head)) else ('',)
        for z in targets:
            def inject(a):
                return Atom(a.pred,tuple(z if x==V else x for x in a.args),a.pos)
            grounded.append((frozenset(inject(a) for a in r.body),inject(r.head)))
    have=set(facts)
    for i in range(len(grounded)+1):
        new=have|{h for cond,h in grounded if cond<=have}
        if new==have:return have
        have=new
    raise RuntimeError('closure failed to reach least fixed point')
