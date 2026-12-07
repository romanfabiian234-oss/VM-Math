"""Bounded parcel stories with declared independence or a shared cause."""
from collections import defaultdict
from fractions import Fraction as Q
import re

from conditional_threshold import chance,Tail

HEADER="The delivery groups act independently. Parcels in the same group arrive together."
GROUP=r'(?P<group>[A-Z][0-9]{1,3})'
ID=r'(?P<name>[A-Z][0-9]{1,3})'
CENTS=r'[0-9]{1,5}(?:\.[0-9]{2})?'
RATE=r'(?:[0-9]{1,4}/[1-9][0-9]{0,3}|[01](?:\.[0-9]{1,6})?)'
G=re.compile(rf'Group {GROUP} arrives with probability (?P<p>{RATE})\.')
B=re.compile(rf'Parcel {ID} belongs to group {GROUP} and is worth \$(?P<v>{CENTS})\.')
OBS=re.compile(r'Record: exactly (?P<count>[0-9]{1,3}) parcels arrived\.')
QUERY=re.compile(rf'What is the chance the arrived parcels are worth at least \$(?P<v>{CENTS})\?')


def solve(text,*,limit=6000):
    if not isinstance(text,str) or len(text)>12_000:
        return Tail('unsupported',None,None,0,0)
    parts=text.splitlines()
    if not 5<=len(parts)<=160 or parts[0]!=HEADER:
        return Tail('unsupported',None,None,0,0)
    o=OBS.fullmatch(parts[-2])
    q=QUERY.fullmatch(parts[-1])
    if not o or not q:
        return Tail('unsupported',None,None,0,0)
    probs={}
    parcels=set()
    batches=defaultdict(list)
    for line in parts[1:-2]:
        a=G.fullmatch(line)
        b=B.fullmatch(line)
        if a:
            key=a['group']
            p=Q(a['p'])
            if key in probs or not 0<=p<=1:
                return Tail('unsupported',None,None,0,0)
            probs[key]=p
        elif b:
            if b['name'] in parcels:
                return Tail('unsupported',None,None,0,0)
            parcels.add(b['name'])
            batches[b['group']].append(int(Q(b['v'])*100))
        else:
            return Tail('unsupported',None,None,0,0)
    if not probs or probs.keys()!=batches.keys() or len(probs)>64:
        return Tail('unsupported',None,None,0,0)
    events=tuple((len(batches[k]),sum(batches[k]),p) for k,p in probs.items())
    return chance(events,int(o['count']),int(Q(q['v'])*100),limit=limit)
