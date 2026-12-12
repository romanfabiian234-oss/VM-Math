"""Offset-preserving candidate adapter; NOT a raw event or subtraction solver.

Positive plain integers through 999 only. Explicit unit mention and selected
coordination patterns; other numeric forms and ambiguous ellipses intentionally
unsupported. A candidate is not necessarily a score, an event or a single use.
Offsets always index the original str in Unicode codepoints, end exclusive.
"""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class Mention:
    begin:int
    end:int
    value:int
    basis:str
    unit_start:int
    unit_end:int

NUM=r'(?<![\w.,/+#:−‐‑–—-])(?P<n>[1-9][0-9]{0,2})'
SPACE=r'(?:\s+|&nbsp;|&#0*160;|&#x0*a0;|\s*[-‐‑‒–—]\s*)'
UNIT=r'(?:yards?|yds?|yarders?)\b'
LITERAL=re.compile(NUM+r'(?P<glue>'+SPACE+r')(?P<u>'+UNIT+r')',re.I)
SHARED=re.compile(NUM+r'(?P<dash>[-‐‑‒–—])?\s+and\s+(?P<article>an?\s+)?\Z',re.I)
EVENTS=re.compile(r'\b(?:field goals|catches|runs|receptions|passes|touchdowns|kicks|returns)\s+(?:of|from|for)\s+\Z',re.I)
PHRASE=re.compile(r'\b(?:made|making|nailing|nailed|kicking|kicked|hitting|hit|booted|booting|converted|converting|got|getting|on|threw|throwing|completed|completing)\s+an?\s+\Z',re.I)
AFTER=re.compile(r'^\s+(?:td|touchdown|field goal|fg|reception|run|pass|rush|kick|catch)\b',re.I)
PLURAL=re.compile(r'^\s+(?:(?:td|touchdown)\s+)?(?:field goals|touchdowns|fgs|tds|receptions|runs|passes|rushes|kicks|catches)\b',re.I)
def explicit(s):
    if type(s)is not str:raise TypeError('built-in str required')
    for m in LITERAL.finditer(s):
        v=int(m['n'])
        if m['glue'].startswith('&'):kind='html_space'
        elif 'er'in m['u'].lower():kind='yarder'
        else:kind='unit'
        yield Mention(m.start('n'),m.end('n'),v,kind,m.start('u'),m.end('u'))

def candidates(s):
    """Recover supported mentions. Return no extra coordinate on bare X and Y."""
    z={}
    for r in explicit(s):
        z[r.begin]=r
        left=max(0,r.begin-128)
        prefix=s[left:r.begin]
        m=SHARED.search(prefix)
        if not m or (left and not m.start('n')):continue
        prev=prefix[:m.start('n')];suffix=s[r.unit_end:r.unit_end+36]
        if EVENTS.search(prev) and not m['article']and s[r.unit_start:r.unit_end].lower()in ('yards','yds'):
            why='shared_event_of'
        elif m['article']and PHRASE.search(prev)and AFTER.match(suffix):
            why='shared_local_event'
        elif m['dash']and PLURAL.match(suffix):
            why='suspended_event'
        else:continue
        a,b=left+m.start('n'),left+m.end('n')
        z.setdefault(a,Mention(a,b,int(m['n']),why,r.unit_start,r.unit_end))
    return tuple(z[k]for k in sorted(z))
