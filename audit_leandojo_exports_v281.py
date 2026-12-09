"""Inert LeanDojo v10 exported JSON; official test members are never read or parsed."""
import argparse, codecs, json, re, tarfile
from collections import Counter,defaultdict
from hashlib import md5,sha256
from pathlib import Path
from experiment_queue import atomic
from audit_formalgeo_proof_source_v266 import digest

PUBLISHED='25e1ee60cd8925b9d2e8673ddcc34b4c'
SHA='19b9a31968229d5bae4b959be9351d92740643d16a58c7f58f6d82795b8a98a4'
EXPECTED={
'leandojo_benchmark_4/novel_premises/train.json':'train',
'leandojo_benchmark_4/novel_premises/val.json':'val',
}
SHAPE=re.compile(r"[^\W\d]\w*['✝₀-₉]*|\S",re.UNICODE)
SPLIT=re.compile(r'([^\s:][^:\n]*)\s*:\s*(.+)')
def array_items(f):
    """Bounded-memory UTF-8 JSON array; never scan neighboring archive members."""
    dec=json.JSONDecoder(); chars=codecs.getincrementaldecoder('utf8')();b='';i=0;end=False
    def add():
        nonlocal b,i,end
        if end:return False
        raw=f.read(1<<17)
        if not raw:end=True
        b=b[i:]+chars.decode(raw,final=end);i=0
        return bool(raw)
    def nonws():
        nonlocal i
        while True:
            while i<len(b) and b[i].isspace():i+=1
            if i<len(b):return b[i]
            if not add():return ''
    if nonws()!='[':raise ValueError('array')
    i+=1;first=True
    while (c:=nonws())!=']':
        if not first:
            if c!=',':raise ValueError('array delimiter')
            i+=1;c=nonws()
        first=False
        if c!='{':raise ValueError('object')
        while True:
            try:r,j=dec.raw_decode(b,i)
            except json.JSONDecodeError:
                if len(b)-i>4<<20 or not add():raise
            else:i=j;break
        if not isinstance(r,dict):raise ValueError('record')
        yield r
    i+=1
    if nonws():raise ValueError('trailing tokens')

def parts(s):
    s=s.strip()
    if s.count('⊢')!=1 or '\ncase ' in s or s.startswith('case '):return
    ctx,goal=s.split('⊢')
    if not goal.strip():return
    locals={}
    for line in ctx.splitlines():
        line=line.strip()
        if not line:continue
        m=SPLIT.fullmatch(line)
        if not m:return
        ns=m[1].split()
        if any(not re.fullmatch(r"[a-zA-Z][a-zA-Z_0-9']{0,19}",n) or n in locals for n in ns):return
        for n in ns:locals[n]=tuple(SHAPE.findall(m[2]))
    return locals,tuple(SHAPE.findall(goal))

def norm(s):
    return ' '.join(s.split())
def alpha(s):
    q=parts(s)
    if not q:return norm(s)
    ctx,goal=q
    labels={k:'$'+str(i) for i,k in enumerate(ctx)}
    def renamed(q):return tuple(labels.get(t,t) for t in q)
    return repr((tuple(renamed(a) for a in ctx.values()),renamed(goal)))

def hashtext(s):
    return sha256(s.encode()).hexdigest()
def connected(t):
    if not isinstance(t,list) or not t:return False
    if any(not all(isinstance(q.get(k),str) and q[k].strip() for k in ('state_before','state_after','tactic')) for q in t):return False
    return all(norm(a['state_after'])==norm(b['state_before']) for a,b in zip(t,t[1:]))
def valid(rows):
    for r in rows:
        f=r['file_path'];n=r['full_name'];t=r['traced_tactics'];c=r['commit']
        if r['url']!='https://github.com/leanprover-community/mathlib4' or not re.fullmatch('[0-9a-f]{40}',c):raise ValueError('source')
        if not re.fullmatch(r'Mathlib(?:/[A-Za-z0-9_]+)+\.lean',f) or not n:continue
        yield n,f,t,c

def select(p,wanted):
    seen=set()
    with tarfile.open(p,'r|gz') as z:
        for m in z:
            name=m.name.removeprefix('./')
            if name not in wanted:continue
            if not m.isfile() or name in seen or not 0<m.size<=850<<20:raise ValueError('member')
            seen.add(name)
            yield wanted[name],array_items(z.extractfile(m))
    if seen!=set(wanted):raise ValueError('archive shape: '+repr(seen))

def check_source(p):
    h=md5(usedforsecurity=False)
    with p.open('rb') as s:
        for b in iter(lambda:s.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=PUBLISHED or digest(p)!=SHA:raise ValueError('archive checksum')

def audit(p):
    check_source(p)
    ds={}; scope={};pins=set()
    for tag,rows in select(p,EXPECTED):
        cnt=Counter();dept=Counter();names=set();files=set();states=set();closure={}
        for n,f,t,c in valid(rows):
            pins.add(c);cnt['record']+=1; names.add(n);files.add(f)
            if not connected(t):cnt['incomplete_or_noncontiguous']+=1;continue
            if len(t)<2:cnt['single step']+=1;continue
            cnt['multistep contiguous']+=1
            if norm(t[-1]['state_after'])!='no goals':cnt['not closed']+=1;continue
            cnt['multistep continuous to no goals']+=1
            state=t[0]['state_before'];k=hashtext(alpha(state)); states.add(k)
            closure[n]=(f,k)
            dept[f.split('/')[1]]+=1
        ds[tag]=(names,files,states,closure)
        scope[tag]={'coverage':dict(cnt),'departments':dict(dept)}
    a,b=ds['train'],ds['val']
    strict={n:(f,k) for n,(f,k) in b[3].items() if f not in a[1] and k not in a[2] and n not in a[0]}
    return dict(splits=scope,source_commits=sorted(pins),shared_name=len(a[0]&b[0]),shared_file=len(a[1]&b[1]),
      shared_contiguous_initial_state_signature=len(a[2]&b[2]),disjoint_closed_validation_proofs=len(strict),
      disjoint_closed_validation_files=len({f for f,_ in strict.values()}),
      strict_seal=hashtext(repr(sorted(strict))),input_sha256=digest(p),fit_admitted=False,
      scope_note='author annotated trace continuity (not rechecked in Lean); official test closed')
def check():
    from io import BytesIO
    assert list(array_items(BytesIO(b'[ {"a":1}, {"b":"\\u00e9"} ]')))==[{'a':1},{'b':'é'}]
    assert alpha('p : Prop\nh : p\n⊢ p')==alpha('q : Prop\nw : q\n⊢ q')
    t=[dict(state_before='s1',state_after='s2',tactic='r'),dict(state_before='s2',state_after='no goals',tactic='c')]
    assert connected(t) and not connected(t[::-1])
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--source',type=Path,required=True);q.add_argument('--out',type=Path,required=True)
    q.add_argument('--threads',type=int,choices=(1,),required=True)
    a=q.parse_args();check();atomic(a.out,audit(a.source))
