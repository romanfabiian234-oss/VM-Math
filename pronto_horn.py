"""Strict unary Horn proof engine for a subset of fictional ontology English."""
from dataclasses import dataclass
import re

ATOM=r'[a-z]{2,40}'
NAME=r'[A-Z][a-z]{1,30}'
ALL=re.compile(rf'(?:Every|Each) (?P<body>.+) is (?P<head>.+)')
THAT=re.compile(r'Everything that is (?P<body>.+?) is (?P<head>.+)')
PLURAL=re.compile(rf'(?P<body>[A-Z][a-z]{{1,35}}puses) are (?P<head>.+)')
FACT=re.compile(rf'(?P<who>{NAME}) is (?P<p>.+)')
LIT=re.compile(rf'(?P<neg>not )?(?:an? )?(?P<word>{ATOM})')
BAD={'is','are','and','or','not','everything','nothing','every','some','only','unless','false','true'}


@dataclass(frozen=True)
class Rule:
    antecedent:tuple
    consequent:tuple


@dataclass(frozen=True)
class Answer:
    status:str
    depth:int | None
    reason:str=''


class Unsupported(ValueError):
    pass


def atom(text):
    v=LIT.fullmatch(text.strip().lower())
    if not v or v['word'] in BAD:
        raise Unsupported('unsupported predicate')
    w=v['word']
    if w.endswith('puses'):
        w=w[:-2]
    return (w,not bool(v['neg']))


def conjunction(text):
    # Multiple conjunction terms are required to have independent simple scope.
    if ' or ' in text or '(' in text or ')' in text:
        raise Unsupported('disjunction or grouping')
    return tuple(atom(v) for v in text.split(' and '))


def parse_entity(text):
    # A sentence may coordinate complete fact clauses about named subjects.
    pieces=re.split(r' and (?=[A-Z][a-z]{1,30} is )',text)
    f=[]
    for s in pieces:
        m=FACT.fullmatch(s)
        if not m or m['who'] in {'Everything','Something','Nothing','Every','Each','Some','None'}:
            raise Unsupported('unsupported ground clause')
        f.extend((m['who'],x) for x in conjunction(m['p']))
    return tuple(f)


def parse_problem(context,question):
    if (not isinstance(context,str) or not isinstance(question,str) or len(context)>18_000
        or not context.endswith('.') or not question.startswith('Prove: ') or not question.endswith('.')):
        raise Unsupported('expected statements and formal prove request')
    sentences=context[:-1].split('. ')
    if not 1<=len(sentences)<=180:
        raise Unsupported('unsupported clause count')
    rules=[]
    facts=[]
    for sentence in sentences:
        rule=next((m for x in (THAT,ALL,PLURAL) if (m:=x.fullmatch(sentence))),None)
        if rule:
            rules.append(Rule(conjunction(rule['body']),conjunction(rule['head'])))
        else:
            facts.extend(parse_entity(sentence))
    query=parse_entity(question[7:-1])
    return tuple(rules),tuple(facts),query


def complement(t):
    return (t[0],not t[1])


def closure(rules, facts, *, rounds=256):
    dist={x:0 for x in facts}
    for _ in range(rounds):
        additions={}
        for r in rules:
            if all(x in dist for x in r.antecedent):
                d=1+max(dist[x] for x in r.antecedent)
                for x in r.consequent:
                    if x not in dist:
                        additions[x]=min(d,additions.get(x,d))
        if not additions:
            break
        dist.update(additions)
    else:
        return dist,False
    return dist,True


def run(context,query,*,rounds=256):
    try:
        rules,known,goal=parse_problem(context,query)
    except Unsupported as exc:
        return Answer('unsupported',None,str(exc))
    people={x for x,_ in (*known,*goal)}
    implied={}
    if len(people)>32:
        return Answer('unsupported',None,'too many entities')
    for p in people:
        found,complete=closure(rules,(a for x,a in known if p==x),rounds=rounds)
        if any(complement(x) in found for x in found):
            return Answer('inconsistent',None,'conflicting premises')
        if not complete:
            return Answer('unresolved',None,'round limit')
        implied[p]=found
    if all(x in implied[p] for p,x in goal):
        return Answer('proved',max(implied[p][x] for p,x in goal))
    if any(complement(x) in implied[p] for p,x in goal):
        return Answer('refuted',None)
    return Answer('unresolved',None,'not derivable using positive rule closure')
