"""Strict small dialect of shipment valuation from noisy shared scanners."""
from collections import defaultdict
from fractions import Fraction as Q
import re

from conditional_moments import Moments
from noisy_probability import inferred
from sensor_dependence import joint_likelihood

HEADER='Shipments are independent. All scanners share the declared calibration error.'
QUERY='What is the expected total value of arrived shipments?'
P=r'(?P<p>[0-9]{1,4}/[1-9][0-9]{0,3}|[01])'
SHIP=re.compile(rf'Shipment (?P<n>D[0-9]{{1,3}}) brings (?P<a>[1-9][0-9]{{0,3}}) parcels worth (?P<b>[0-9]{{1,6}}) credits if it arrives; probability {P}\.')
COMMON=re.compile(rf'Shared error (?P<e>-?[0-9]{{1,3}}) has probability {P}\.')
PRIVATE=re.compile(rf'Scanner (?P<n>S[0-9]{{1,3}}) has private error (?P<e>-?[0-9]{{1,3}}) with probability {P}\.')
READ=re.compile(r'Scanner (?P<n>S[0-9]{1,3}) reported (?P<t>-?[0-9]{1,4}) parcels\.')


def solve(text,*,limit=4096):
    fail=Moments('unsupported',None,None,None,0,0)
    if not isinstance(text,str) or len(text)>18_000:
        return fail
    lines=text.splitlines()
    if not 6<=len(lines)<=200 or lines[0]!=HEADER or lines[-1]!=QUERY:
        return fail
    shipments={}
    common={}
    read={}
    private=defaultdict(dict)
    for line in lines[1:-1]:
        m=SHIP.fullmatch(line)
        if m:
            if m['n'] in shipments:
                return fail
            p=Q(m['p'])
            if not 0<=p<=1:
                return fail
            shipments[m['n']]=(int(m['a']),int(m['b']),p)
            continue
        m=READ.fullmatch(line)
        if m:
            if m['n'] in read:
                return fail
            read[m['n']]=int(m['t'])
            continue
        m=COMMON.fullmatch(line)
        branch=common
        if not m:
            m=PRIVATE.fullmatch(line)
            if not m:
                return fail
            branch=private[m['n']]
        e=int(m['e'])
        p=Q(m['p'])
        if e in branch or not 0<=p<=1:
            return fail
        branch[e]=p
    if not shipments or not read or private.keys()!=read.keys():
        return fail
    try:
        l=joint_likelihood(tuple(read.values()),common,tuple(private[k] for k in read))
    except ValueError:
        return fail
    return inferred(tuple(shipments.values()),l,limit=limit)
