"""VM-Math: small standalone relation scorer using only Python's standard library.

Load a byte string plus its *independently trusted* SHA-256. The archive
contains just a version tag and 1658 little-endian floats. Train locally with
d12a_tiny_build.py. No network calls, remote model, pickle or generated code.

This is the standalone control, NOT the higher-scoring GRU hybrid. Strict
plain-prose input by default. Two arithmetic actions and 2–6 unsigned numeric
literals only. At arity two an extra constant is guessed from lexical cues.
A checked signed integer answer need not answer the intended question.
"""
import argparse,hashlib,json,math,re,struct
from functools import lru_cache
from itertools import permutations,product
from pathlib import Path

TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]",re.I)
def parse(prompt):
    if type(prompt) is not str or not 1<=len(prompt)<=2048:raise ValueError('prompt length')
    prompt=prompt.replace('’',"'")
    if not prompt.isascii() or re.search(r'[A-Za-z_]\d|\d[A-Za-z_]|\d[.,:/-]\d|(?<!\d)-\s*\d|\d\s*%|[\x00-\x08]',prompt):
        raise ValueError('unsupported number form')
    words=TOKEN.findall(prompt.lower())
    ns=tuple(int(s) for s in words if s.isdigit())
    return tuple('<n>' if s.isdigit() else s for s in words),ns

def validate(tokens,ns):
    if not 3<=len(ns)<=6 or any(type(i) is not int or not 0<=i<=999999 for i in ns):
        raise ValueError('need 3-6 unsigned <=6-digit physical slots')
    if len(tokens)>150 or tokens.count('<n>')!=len(ns) or any(type(t) is not str or not t or len(t)>256 or any(ch.isdigit() for ch in t) for t in tokens):
        raise ValueError('incorrect masked token or numeral count')
def apply(a,o,b):
    if o==0:return a+b
    if o==1:return a-b
    if o==2:return a*b
    if o==3:return a//b if b and a%b==0 else None
    raise ValueError('invalid operation')

def runplan(ns,plan):
    i,j,k,u,v=plan
    if not len({i,j,k})==3 or max(i,j,k)>=len(ns) or min(i,j,k)<0:raise ValueError('bad role')
    mid=apply(ns[i],u,ns[j])
    if mid is None:return None
    if v==4:return ns[k]-mid
    if v==5:return apply(ns[k],3,mid)
    return apply(mid,v,ns[k])

def parse_extended(text):
    t,ns=parse(text)
    if len(ns)==2:validate(t+('<n>',),ns+(1,))
    else:validate(t,ns)
    return t,ns

KEYWORDS={
  2:'twice double doubled pair pairs half halves two',
  3:'triple tripled thrice third thirds three',
  4:'quadruple quarter quarters fourth four',
  7:'seven week weeks',
  12:'twelve dozen dozens year years',
  60:'sixty hour hours minute minutes'}

def lexical_atom(t):
    found=[k for k,v in KEYWORDS.items() if set(v.split())&set(t)]
    return found[0] if found else 2

_NUM=re.compile(r'[0-9]+(?:,[0-9]+)*')
_PLAIN=re.compile(r'(?:0|[1-9][0-9]{0,5})')
_GROUP=re.compile(r'[1-9][0-9]{0,2},[0-9]{3}')
_HAZARDS=(
    ('unsupported character',r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f_]|<\s*n\s*>'),
    ('percent is not an integer literal',r'%|\b(?:percent(?:age)?s?|per\s+cent)\b'),
    ('decimal or malformed punctuation',r'\.\d|\d\s+\.\s*\d|\d[.,]{2,}\s*\d|\d\s+,\d'),
    ('signed or symbolic quantity',r'[+\-]\s*[($]*\s*\d|\$\s*[+-]\s*\d|\(\s*\$\s*\d+\s*\)'),
    ('compound quantity',r'\d\s*[:/*^=]\s*[$(]?\s*\d|\d\s+[0-9]'),
    ('attached identifier',r'[A-Za-z]\d|\d[A-Za-z]'),
)
def normalize(text,*,grouped_thousands=False):
    if type(grouped_thousands) is not bool:raise ValueError('explicit grouping policy required')
    if type(text) is not str or not 1<=len(text)<=2048:raise ValueError('prompt length')
    text=text.replace('’',"'")
    if not text.isascii():raise ValueError('non-ASCII input')
    # Do not interpret encoded markup as plain visible numbers or signs.
    if re.search(r'&\s*(?:#|[A-Za-z][A-Za-z0-9]*\s*;)|#\s*\d',text):
        raise ValueError('encoded markup or numeric identifier')
    # The supported front end is ordinary prose, not infix math. Scan
    # structural separators even when one or both literals have wrappers.
    if re.search(r'[+/*^=<>|~\x60\\]|[\[\]{}]',text):
        raise ValueError('symbolic expression')
    if re.search(r'-(?![A-Za-z])[^A-Za-z0-9]*\d',text):
        raise ValueError('signed expression')
    if re.search(r'\d\s*[\x27\x22]+\s*\d',text):
        raise ValueError('ambiguous digit separator')
    if re.search(r'\d[^A-Za-z0-9]*:[^A-Za-z0-9]*\d',text):
        raise ValueError('compound time or ratio')
    if re.search(r'\d\s*[xX]\s*\d',text):
        raise ValueError('symbolic multiplication')
    # Parenthesis, dollar signs and quotes can be useful in stories.
    # They cannot make two bare digits a single grouping or a clean list.
    visible=list(_NUM.finditer(text))
    for prev,nxt in zip(visible,visible[1:]):
        gap=text[prev.end():nxt.start()]
        if re.fullmatch(r'[^A-Za-z0-9]*[xXeE][^A-Za-z0-9]*',gap):
            raise ValueError('wrapped multiplication or scientific notation')
        if not re.search('[A-Za-z]',gap) and not re.fullmatch(r'[)\x27\x22 ]*[,.;!?]\s+[($\x22\x27 ]*',gap):
            raise ValueError('ambiguous neighboring literals')
    for reason,pattern in _HAZARDS:
        if re.search(pattern,text,re.I):raise ValueError(reason)
    def number(m):
        s=m[0]
        if _PLAIN.fullmatch(s):return s
        if grouped_thousands and _GROUP.fullmatch(s):return s.replace(',','')
        raise ValueError('expected unsigned integer with at most six digits')
    clean=_NUM.sub(number,text)
    tokens,values=parse_extended(clean)
    if tuple(map(int,re.findall(r'[0-9]+',clean)))!=values:
        raise ValueError('quantity boundary mismatch')
    return clean,(tokens,values)

CUES=tuple(set(g.split()) for g in (
    'per each every apiece daily hourly weekly',
    'fewer less difference than compared',
    'more extra another additional greater larger',
    'total sum combined together altogether overall all',
    'remaining left rest still remain needed need',
    'lost gave spent sold removed away ate broken',
    'received got added earned more gained purchased',
    'divided evenly equally split shared groups',
    'times double triple twice half third quarter dozen',
    'day week month year minute second hour',
    '$ money cost costs price dollars cents paid pay',
    'before originally initial started first last',
    'after then now eventually final finally',
    'if when suppose until',
))
IGNORE=set('the a an this these that those their his her its from of for as to at from how much many had have has was were is are did could would should can it he she they in on which what and who'.split())
def lemma(s):
    if len(s)>4 and s.endswith('ies'):return s[:-3]+'y'
    if len(s)>3 and s.endswith('s') and not s.endswith('ss'):return s[:-1]
    return s
def terms(s):
    return set(lemma(w) for w in s if w not in IGNORE and (w.isalpha() or w=='$'))
def marks(s):
    ss=terms(s)
    return [bool(ss & g) for g in CUES]
def features(t):
    visible=tuple(i for i,w in enumerate(t) if w=='<n>')
    boundary=[i for i,w in enumerate(t[:-1]) if w in ('.','!','?')]
    n=max(3,len(visible));q=boundary[-1]+1 if boundary else 0
    goal=t[q:];ask=terms(goal)
    doc=[1,len(visible)==2,n>3,len(boundary)>=2,any(w=='<n>' for w in goal)]+marks(t)+marks(goal)
    props=[];pos=[];spans=[];unit=[];slots=[]
    for j in range(n):
        present=j<len(visible)
        i=visible[j] if present else -1
        L=max([v for v in boundary+list(visible) if v<i],default=-1)+1
        R=min([v for v in boundary+list(visible) if v>i],default=len(t))
        left=t[max(L,i-5):i] if present else ()
        right=t[i+1:min(R,i+6)] if present else ()
        local=terms(left+right)
        first=next((lemma(w) for w in right if w.isalpha() and w not in IGNORE),None)
        slots.append(i);spans.append(local);unit.append(first)
        props.append([present and i>=q,first in ask,bool(terms(left)&ask),bool(terms(right)&ask),
                      min(3,len(local&ask))/3,'$' in left[-1:],i==L,i+1==R,len(right)<2]+marks(left)+marks(right))
        pos.append([1,not present,j==0,j==n-1,j/(n-1),i/max(1,len(t)),len(visible)==2])
    pair=[];orient=[]
    for i,ii in enumerate(slots):
        for j,jj in enumerate(slots):
            a,b=sorted((ii,jj));both=a>=0 and b>a
            common=spans[i]&spans[j];between=t[a+1:b] if both else ()
            pair.append([both and not any(x in ('.','!','?') for x in between),
                both and (unit[i]==unit[j] and unit[i] is not None),
                bool(common),bool(common&ask),unit[i] in spans[j],unit[j] in spans[i],
                min(3,len(common))/3.0,any(w==',' for w in between)]+marks(between))
            orient.append([i<j,abs(i-j)==1,both and abs(ii-jj)<=5])
    perm=list(range(n))
    realigned=[a+props[perm[i]] for i,a in enumerate(pos)]
    paired=[orient[i*n+j]+pair[perm[i]*n+perm[j]] for i in range(n) for j in range(n)]
    return doc,realigned,paired

SHAPES=((33,24),(44,14),(25,10))
MAGIC=b'VMG1'
COUNT=sum(a*b for a,b in SHAPES)

def encode(rows,precision='float32'):
    if precision not in ('float32','float64'):raise ValueError('precision')
    data=[]
    for table,(n,m) in zip(rows,SHAPES,strict=True):
        if len(table)!=n or any(len(row)!=m for row in table):raise ValueError('coefficient shape')
        data.extend(float(z) for row in table for z in row)
    if not all(math.isfinite(v) and abs(v)<10000. for v in data):raise ValueError('coefficient range')
    tag=b'f' if precision=='float32' else b'd'
    return MAGIC+tag+struct.pack('<'+str(COUNT)+tag.decode(),*data)

def read(blob,want):
    if type(blob) is not bytes or len(blob) not in (5+4*COUNT,5+8*COUNT) or hashlib.sha256(blob).hexdigest()!=want:
        raise ValueError('archive integrity')
    fmt='f' if len(blob)==5+4*COUNT else 'd'
    if blob[:5]!=MAGIC+fmt.encode('ascii'):raise ValueError('archive format')
    data=struct.unpack_from('<'+str(COUNT)+fmt,blob,5)
    if not all(math.isfinite(v) and abs(v)<10000. for v in data):raise ValueError('coefficient range')
    i=0;tables=[]
    for n,m in SHAPES:
        tables.append(tuple(data[j:j+m] for j in range(i,i+n*m,m)));i+=n*m
    return tuple(tables)
def project(row,table):
    z=[0.]*len(table[0])
    for a,w in zip(row,table,strict=True):
        if a:
            for i,x in enumerate(w):z[i]+=a*x
    return z

@lru_cache(maxsize=4)
def index(n):
    return tuple(((i,j,k,u,v),u*6+v,14*i+u,14*j+4+u,14*k+8+v,
           10*(i*n+j)+u,10*(i*n+k)+4+v,10*(j*n+k)+4+v)
        for i,j,k in permutations(range(n),3) for u,v in product(range(4),range(6)))

class Tiny:
    def __init__(self,blob,digest):
        self.table=read(blob,digest)
    def _scores(self,t,n):
        doc,slots,edges=features(t)
        a=project(doc,self.table[0])
        b=[v for row in slots for v in project(row,self.table[1])]
        c=[v for row in edges for v in project(row,self.table[2])]
        for p,w,x,y,z,d,e,f in index(n):
            yield p,a[w]+b[x]+b[y]+b[z]+c[d]+c[e]+c[f]
    def predict(self,text,*,grouped_thousands=False):
        try:clean,(t,ns)=normalize(text,grouped_thousands=grouped_thousands)
        except ValueError as exc:return dict(status='abstain',reason=str(exc))
        atom=lexical_atom(t) if len(ns)==2 else None
        vals=ns+(atom,) if atom is not None else ns
        best=-math.inf;plan=None;answer=None
        for p,w in self._scores(t,len(vals)):
            if w>best:
                y=runplan(vals,p)
                if y is None:continue
                best=w;plan=p;answer=y
        if plan is None:raise ArithmeticError('missing integer candidate')
        return dict(status='research_candidate',domain='integer',pooling='path',slots=vals,implicit_atom=atom,
            plan=plan,checked_integer_answer=answer)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('digest')
    parser.add_argument('prompt')
    parser.add_argument('--grouped-thousands',action='store_true')
    args=parser.parse_args()
    with args.archive.open('rb') as f:payload=f.read(5+8*COUNT+1)
    engine=Tiny(payload,args.digest)
    print(json.dumps(engine.predict(args.prompt,grouped_thousands=args.grouped_thousands)))
