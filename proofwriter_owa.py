"""Strict forward Horn inference over a bounded ProofWriter-style English fragment."""
from collections import defaultdict,deque
from dataclasses import dataclass
import re

V='?'
TERMS=r'(?:[A-Z][a-z]{1,24}|(?:[Tt]he) [a-z]{2,24}|someone|something|anyone|anything|they|it|that thing|that person)'
WORD=r'[a-z]{2,30}'
REL={'sees':'see','likes':'like','visits':'visit','needs':'need','chases':'chase','eats':'eat',
     'loves':'love','helps':'help','follows':'follow','pursues':'pursue','observes':'observe'}
NEGREL='|'.join(sorted(set(REL.values())))
REGREL='|'.join(REL)
ATTR=re.compile(rf'(?P<s>{TERMS}) (?:is|are) (?P<qual>.+)')
BINARY=re.compile(rf'(?P<s>{TERMS}) (?:(?P<p>{REGREL})|(?:does|do) not (?P<n>{NEGREL})) (?P<o>{TERMS})')
ALL=re.compile(r'(?P<body>(?:All |Every |Each )?[A-Za-z ,]+?) (?P<category>people|things|animals|person|thing|animal) (?:are|is) (?P<head>.+)')
VALID=re.compile(rf'(?:not )?(?:an? )?(?P<name>{WORD})')
BANNED={'not','also','and','or','are','was','were','this','that','very','sometimes','often','known','true','false',
        'something','someone','everything','nothing','person','people'}

TERMS_WIDE=TERMS.replace('[a-z]{2,24}|someone','(?:bald eagle|[a-z]{2,24})|someone')
REL_WIDE=REL|{v:v for v in REL.values()}
BINARY_WIDE=re.compile(rf'(?P<s>{TERMS_WIDE}) (?:(?P<p>{"|".join(REL_WIDE)})|(?:does|do) not (?P<n>{NEGREL})) (?P<o>{TERMS_WIDE})')
ATTR_WIDE=re.compile(rf'(?P<s>{TERMS_WIDE}) (?:is|are) (?P<qual>.+)')


class Unsupported(ValueError):
    pass


@dataclass(frozen=True)
class Atom:
    pred:str
    args:tuple[str,...]
    pos:bool=True


@dataclass(frozen=True)
class Rule:
    body:tuple[Atom,...]
    head:Atom


def term(x,variables):
    t=x.lower()
    if t in ('someone','something','anyone','anything','they','it','that thing','that person'):
        if not variables:
            raise Unsupported('unbound pronoun')
        return V
    return t.removeprefix('the ')


def simple_adj(s,x):
    m=VALID.fullmatch(s)
    if not m or m['name'] in BANNED:
        raise Unsupported('unsupported attribute')
    return Atom(m['name'],(x,),not s.startswith('not '))


def statement(s,variables=False,inherit=None,wide=False):
    if ',' in s or ' or ' in s:
        raise Unsupported('ambiguous coordination')
    b=(BINARY_WIDE if wide else BINARY).fullmatch(s)
    if b:
        subj,obj=term(b['s'],variables),term(b['o'],variables)
        return (Atom((REL_WIDE if wide else REL)[b['p']] if b['p'] else b['n'],(subj,obj),b['n'] is None),),subj
    g=(ATTR_WIDE if wide else ATTR).fullmatch(s)
    if g:
        subj=term(g['s'],variables)
        return (simple_adj(g['qual'],subj),),subj
    if inherit is not None:
        return (simple_adj(s,inherit),),inherit
    raise Unsupported('unsupported fact or clause')


def conjunction(s,variables,wide=False):
    inherited=None
    atoms=[]
    for phrase in s.split(' and '):
        got,inherited=statement(phrase,variables,inherit=inherited,wide=wide)
        atoms.extend(got)
    return tuple(atoms)


def parse_rule(s,wide=False):
    if s.startswith('If '):
        bs,sep,hs=s[3:].partition(' then ')
        if not sep or ' then ' in hs:
            raise Unsupported('unsupported conditional')
        body=conjunction(bs,True,wide)
        head=conjunction(hs,True,wide)
    else:
        m=ALL.fullmatch(s)
        if not m:
            return None
        subj=m['body'].lower()
        for pre in ('all ','every ','each '):
            if subj.startswith(pre):
                subj=subj.removeprefix(pre)
                break
        vals=[x.strip() for x in re.split(r',\s*(?:and\s+)?| and ',subj)]
        body=tuple(simple_adj(x,V) for x in vals)
        head=tuple(simple_adj(x,V) for x in m['head'].removeprefix('also ').split(' and '))
    if any(V in h.args for h in head) and not any(V in a.args for a in body):
        raise Unsupported('unbound head variable')
    return tuple(Rule(body,h) for h in head)


def parse_theory(s,*,wide=False):
    if not isinstance(s,str) or not s.endswith('.') or len(s)>3500:
        raise Unsupported('invalid theory boundary')
    facts=[]
    rules=[]
    for line in s[:-1].split('. '):
        given=parse_rule(line,wide)
        if given is None:
            facts.extend(conjunction(line,False,wide))
        else:
            rules.extend(given)
    return tuple(facts),tuple(rules)


def parse_query(s,*,wide=False):
    if not isinstance(s,str) or not s.endswith('.') or len(s)>280:
        raise Unsupported('invalid query format')
    ans=conjunction(s[:-1],False,wide)
    if len(ans)!=1:
        raise Unsupported('query must be atomic')
    return ans[0]


def ground(atom,name):
    return Atom(atom.pred,tuple(name if x==V else x for x in atom.args),atom.pos)


def closure(facts,rules,*,extra=(),limit=18000):
    names={a for x in (*facts,*extra) for a in x.args}
    for r in rules:
        names.update(x for a in (*r.body,r.head) for x in a.args if x!=V)
    if len(names)>80:
        raise Unsupported('domain bound')
    q=deque(set(facts))
    seen=set(q)
    watch=defaultdict(list)
    wanted=[]
    owed=[]
    for r in rules:
        values=names if any(V in a.args for a in (*r.body,r.head)) else ('',)
        for x in values:
            body={ground(a,x) for a in r.body}
            j=len(wanted)
            if j>=limit:
                raise Unsupported('rule expansion bound')
            wanted.append(ground(r.head,x))
            owed.append(len(body))
            for t in body:
                watch[t].append(j)
    while q:
        next_=q.popleft()
        for j in watch[next_]:
            owed[j]-=1
            if owed[j]==0 and wanted[j] not in seen:
                seen.add(wanted[j])
                q.append(wanted[j])
    return seen


def opposite(a):
    return Atom(a.pred,a.args,not a.pos)


def decide(known,q):
    if q in known and opposite(q) in known:
        return 'inconsistent'
    if q in known:
        return 'proved'
    if opposite(q) in known:
        return 'refuted'
    return 'unknown'
