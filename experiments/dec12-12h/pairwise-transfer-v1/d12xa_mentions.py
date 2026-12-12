"""Anonymous mention sequence for raw masked VM-Math stories.
The channel names no entity and does not receive numeric magnitudes. Repeated
surface forms are not a proof of coreference. Connect prior or next occurrence
only when a token has a content key. Direction and syntax remain visible.
"""
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple
import d12xa_reference as R
import d12xa_operation as O
AXES={
 'long':'length','length':'length','lengths':'length',
 'wide':'width','width':'width','widths':'width',
 'tall':'height','high':'height','height':'height','heights':'height',
 'deep':'depth','depth':'depth','depths':'depth',
 'broad':'breadth','breadth':'breadth',
}
AUX=set('it he she they how what who where that there which this when here let why we i you one everybody nobody someone anyone something nothing'.split())
SPLIT=set('and or first last from before after then next but while instead until now later finally also aside once with another'.split())
DESC=set('long tall high wide deep broad'.split())
IGNORED=(R.SKIP|SPLIT|R.PUNCT|AUX|set.union(*map(set,O.GROUPS)))-set(R.PRONOUN)
def key(w,mode):
    if w in R.PRONOUN:return R.PRONOUN[w]
    if mode=='surface':return w if w.isalpha()and w not in IGNORED else None
    if w.endswith("'s")and w[:-2]not in AUX:w=w[:-2]
    if w in AXES:return AXES[w]
    if not w.isalpha()or w in IGNORED:return None
    return w
class Graph(NamedTuple):
    vectors:tuple
    before:tuple
    after:tuple
    slots:tuple
def _links(keys):
    n=len(keys);before=[-1]*n;after=[-1]*n;last={}
    for i,w in enumerate(keys):
        if w is None:continue
        if w in last:
            j=last[w];before[i]=j;after[j]=i
        last[w]=i
    return tuple(before),tuple(after)
@lru_cache(maxsize=4096)
def encode(t,mode='ordered'):
    if mode not in ('ordered','surface','anonymous','rewired'):raise ValueError('mode')
    n=len(t)
    if not 2<=t.count('<n>')<=6 or n>150:raise ValueError('masked story required')
    slots=tuple(i for i,w in enumerate(t)if w=='<n>')
    keys=[key(w,mode)for w in t]
    if mode=='anonymous':keys=[None]*n
    if mode=='rewired':
        ix=[i for i,v in enumerate(keys)if v]
        vals=[keys[i]for i in ix]
        if len(ix)>1:
            shift=1+int(R.B.fingerprint(t),16)%(len(ix)-1)
            for i,v in zip(ix,vals[shift:]+vals[:shift]):keys[i]=v
    left,right=_links(keys)
    ask=max((i for i,w in enumerate(t)if w in ('what','which','how','calculate','find','determine')),default=n)
    seq=[]
    for j,w in enumerate(t):
        marks=[w in g for g in O.GROUPS]
        marks.extend([w=='<n>',w in R.PUNCT,w in SPLIT,w in R.REL,w in R.PRONOUN,
                      w in DESC,w in AXES,j>=ask,w.endswith("'s"),w in ('who','which','that'),
                      w in ('by','than','as','compared'),left[j]>=0,right[j]>=0,
                      j>0 and t[j-1]=='<n>',j+1<n and t[j+1]=='<n>'])
        seq.append(tuple(map(int,marks)))
    return Graph(tuple(seq),left,right,slots)
