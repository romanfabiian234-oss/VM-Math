"""Strict text projection into complete role sets under a declared contract."""
import re

from clause_consensus import consensus
from clause_scope import POSITIVE

ANY=frozenset(('observed','ask','excluded'))
NAME=r'(?P<f>[a-z]{2,20})'
POS='(?:'+'|'.join(POSITIVE)+')'
GOOD=rf'(?P<good>{POS})'
BAD=rf'(?P<bad>{POS})'
PAIRS=(
    re.compile(rf'{NAME} is {GOOD}, not {BAD}\.'),
    re.compile(rf'{NAME}: not {BAD}, but {GOOD}\.'),
    re.compile(rf'{NAME} remains {GOOD} rather than {BAD}\.'),
    re.compile(rf'{NAME}: {GOOD} instead of {BAD}\.'),
)
NEG=re.compile(rf'{NAME} is neither {GOOD} nor {BAD}\.')


def classify(text,field):
    if not isinstance(text,str) or not isinstance(field,str) or len(text)>140:
        return ANY
    for regex in (*PAIRS,NEG):
        found=regex.fullmatch(text)
        if not found or found['f']!=field:
            continue
        g,b=POSITIVE[found['good']],POSITIVE[found['bad']]
        if g==b:
            return ANY
        if regex is NEG:
            return frozenset(('excluded',))
        return frozenset(('observed' if g==0 else 'ask',))
    return ANY


def solve_typed(weights, observations, fields, phrases, *, truthful=False, budget=4096):
    """Input fields/values are already independently grounded; reject missing bindings."""
    if (len(fields)!=4 or len(set(fields))!=4 or len(phrases)!=4 or
            not all(isinstance(x,str) and re.fullmatch(r'[a-z]{2,20}',x) for x in fields)):
        raise ValueError("four distinct field identifiers and clauses required")
    allowed=tuple(classify(t,f) for f,t in zip(fields,phrases))
    return consensus(weights,observations,allowed,truthful=truthful,budget=budget)
