"""A closed ledger dialect with explicitly grounded unknown amounts."""
from dataclasses import dataclass
from fractions import Fraction as Q
import re

from affine_parameters import Assignment,reduce_query
from affine_slice import Write


NAME=r'[A-Z][a-z]{1,19}'
NUM=r'-?[0-9]{1,7}(?:\.[0-9]{1,5})?'
PARAM=r'[a-z][a-z0-9]{0,14}'
DIRECT={
    'set':re.compile(rf'(?P<owner>{NAME}) now holds (?P<n>{NUM}) credits\.'),
    'add':re.compile(rf'(?P<owner>{NAME}) gains (?P<n>{NUM}) credits\.'),
    'subtract':re.compile(rf'(?P<owner>{NAME}) loses (?P<n>{NUM}) credits\.'),
    'unknown':re.compile(rf'Only (?P<owner>{NAME})\'s balance changes; its new balance is unknown\.'),
    'input':re.compile(rf'(?P<owner>{NAME}) gains an amount denoted (?P<p>{PARAM})\.'),
    'copy':re.compile(rf'(?P<owner>{NAME}) sets the balance equal to (?P<source>{NAME})\'s\.'),
}
BOUND=re.compile(rf'Amount (?P<p>{PARAM}) is between (?P<a>{NUM}) and (?P<b>{NUM}) credits\.')


@dataclass(frozen=True)
class TextAnswer:
    status:str
    minimum:Q | None
    maximum:Q | None


def solve(initial,events,*,query,subtract=None):
    """All credit balances are exact rational values; parser accepts no hidden effects."""
    if len(initial)>40 or len(events)>128 or not all(isinstance(x,str) and re.fullmatch(NAME,x) for x in initial):
        return TextAnswer('unsupported',None,None)
    indices={k:i for i,k in enumerate(initial)}
    if query not in indices or (subtract is not None and (subtract not in indices or query==subtract)):
        return TextAnswer('unsupported',None,None)
    known={}
    binds={}
    program=[]
    for j,line in enumerate(events):
        if not isinstance(line,str) or len(line)>200:
            return TextAnswer('unsupported',None,None)
        b=BOUND.fullmatch(line)
        if b:
            pair=Q(b['a']),Q(b['b'])
            if pair[0]>pair[1] or b['p'] in known:
                return TextAnswer('unsupported',None,None)
            known[b['p']]=pair
            continue
        node=None
        for tag,p in DIRECT.items():
            m=p.fullmatch(line)
            if not m:
                continue
            if m['owner'] not in indices:
                return TextAnswer('unsupported',None,None)
            dst=indices[m['owner']]
            if tag=='unknown':
                # This unknown is not the same as any other unknown event.
                key=f'?{j}'
                binds[key]=None,None
                node=Assignment(Write(dst,()),((key,1),))
            elif tag=='input':
                key=m['p']
                binds.setdefault(key,(None,None))
                node=Assignment(Write(dst,((dst,1),)),((key,1),))
            elif tag=='copy':
                if m['source'] not in indices:
                    return TextAnswer('unsupported',None,None)
                node=Assignment(Write(dst,((indices[m['source']],1),)))
            else:
                n=Q(m['n'])
                terms=() if tag=='set' else ((dst,1),)
                node=Assignment(Write(dst,terms,-n if tag=='subtract' else n))
            break
        if node is None:
            return TextAnswer('unsupported',None,None)
        program.append(node)
    if not known.keys()<=binds.keys():
        return TextAnswer('unsupported',None,None)
    binds.update(known)
    state=tuple(initial.values())
    dst=indices[query]
    if subtract is not None:
        program.append(Assignment(Write(len(state),((dst,1),(indices[subtract],-1)))))
        dst=len(state)
        state=(*state,0)
    if len(binds)>128:
        return TextAnswer('unresolved',None,None)
    result=reduce_query(state,tuple(program),dst,binds)
    return TextAnswer(result.status,result.minimum,result.maximum)
