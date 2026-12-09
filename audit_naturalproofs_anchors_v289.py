"""Inert, trained-scope author JSON and two actually cited reference contrast."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import md5,sha256
from pathlib import Path
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
PIN={'proofwiki.json':'f6d0cfcbfa91b47c9390ca654351fa46','stacks.json':'1cc83913a9d34d469e9e75d693d8a404'}
WIKI=re.compile(r'\[\[([^\[\]|]+)(?:\|[^\[\]]*)?\]\]')
STACKS=re.compile(r'\\(?:ref|eqref|cite)\{([^{}]+)\}')
TOK=re.compile(r"[^\W\d_]\w*|\d+|[=+<>≤≥∈∉]",re.UNICODE)
SENT=re.compile(r'(?<=[.!?])\s+|(?<!\$)\n{2,}')
FILLER={'lemma','theorem','proposition','corollary','definition','equation','section','by','see'}
def texts(d):
    if not isinstance(d.get('contents'),list) or not all(isinstance(x,str) for x in d['contents']):return ''
    return ' '.join(d['contents']).strip()
def tokens(s):
    return tuple(k.casefold() for k in TOK.findall(s) if k.casefold() not in FILLER)
def masks(s,rx):
    return rx.sub(' ',s)
def references(key,p,rx):
    # Require exact author alias and Id correspondence, not substring match.
    q=p.get('refs'),p.get('ref_ids')
    if not all(isinstance(v,list) for v in q) or len(q[0])!=len(q[1]):return {}
    ids=defaultdict(set)
    for a,i in zip(*q):
        if isinstance(a,str) and isinstance(i,int):ids[a.strip()].add(i)
    by=defaultdict(list)
    for line in SENT.split(texts(p)):
        matches=list(rx.finditer(line))
        if len(matches)!=1:continue
        a=matches[0][1].strip()
        if len(ids.get(a,()))!=1:continue
        i=next(iter(ids[a]))
        clean=tokens(masks(line,rx))
        if 6<=len(clean)<=100:
            by[i].append(clean)
    return {i:X[0] for i,X in by.items() if len(X)==1}
def sha(x):
    return sha256(repr(x).encode()).hexdigest()
def strip_formal(s,rx):
    s=rx.sub(' ',s);s=re.sub(r'\$+[^$]*\$+',' MATH ',s)
    return tuple('NUM' if x.isdecimal() else x for x in tokens(s))
def one(p):
    with p.open('rb') as f:
        m=md5(usedforsecurity=False)
        for b in iter(lambda:f.read(1<<20),b''):m.update(b)
        if m.hexdigest()!=PIN[p.name]:raise ValueError('author checksum')
    with p.open() as f:j=json.load(f)
    ds=j['dataset'];s=j['splits']['train'];refset=set(s['ref_ids'])
    th={x['id']:x for x in ds['theorems']}; known={}
    wiki=p.name=='proofwiki.json';rx=WIKI if wiki else STACKS
    ct=Counter();pairs={};seen=set()
    def labeltokens(x):
        return tokens(x.get('title','')) if wiki else ()
    def leak(t,lt):
        # Require titles with distinctive >=3 terms, not generic one-word citations.
        n=len(lt)
        return n>=3 and any(t[i:i+n]==lt for i in range(len(t)-n+1))
    for i,pi in s['examples']:
        d=th[i];root=texts(d)
        src=strip_formal(root,rx)
        if len(src)<6:continue
        k=sha(src);seen.add(k)
        if i in pairs:continue
        ct['train example']+=1
        proof=d['proofs'][pi]
        mapped=references(i,proof,rx)
        skip=set(d.get('ref_ids',[]))|{i}
        shortlist=[]
        for ref,q in sorted(mapped.items()):
            if ref in skip or ref not in refset or ref not in th:continue
            r=th[ref]
            if r.get('type')!='theorem':continue
            v=known.setdefault(ref,tokens(masks(texts(r),rx)))
            if not 6<=len(v)<=140 or leak(q,labeltokens(r)) or v==q:continue
            if len(set(q)&set(v))/max(1,len(set(q)|set(v)))>=.85:continue
            shortlist.append((ref,q,v))
        if len(shortlist)<2:continue
        ct['two eligible distinct theorem anchors']+=1
        chosen=None
        for ix,(a,q,s1) in enumerate(shortlist):
            for b,w,s2 in shortlist[ix+1:]:
                if q==w or s1==s2 or min(len(s1),len(s2))*2<max(len(s1),len(s2)):continue
                if min(len(q),len(w))*2<max(len(q),len(w)):continue
                if len(set(s1)&set(s2))/max(1,len(set(s1)|set(s2)))>=.85:continue
                chosen=(q,w,s1,s2);break
            if chosen:break
        if not chosen:continue
        groups=d.get('categories',[])
        g=groups[0] if groups else 'uncategorized'
        pairs[i]=(k,g,chosen)
    return dict(ct),pairs,seen
def metric(a,b,n):
    fn=lambda t:set(zip(*(t[i:] for i in range(n))))
    p,q=fn(a),fn(b)
    return len(p&q)/max(1,len(p|q))
def score(rows,other):
    stats=Counter();groups=set();roots=set(); examples=[]
    for i,(k,g,v) in sorted(rows.items()):
        if k in other or k in roots:continue
        roots.add(k);groups.add(g);examples.append((i,k))
        a,b,c,d=v
        for n in (1,2):
            s1,s2=metric(a,c,n)-metric(a,d,n),metric(b,d,n)-metric(b,c,n)
            for key,s in [('individual',s1),('individual',s2),('joint_assignment',s1+s2),('both_local',min(s1,s2))]:
                stats[f'{key}_{n}_correct']+=int(s>1e-9)
                stats[f'{key}_{n}_ties']+=int(abs(s)<=1e-9)
    return dict(roots=len(roots),categories=len(groups),seal=sha(examples),baseline=dict(stats))
def audit(root):
    p,q=[one(root/f) for f in PIN]
    return dict(coverage={f:r[0] for f,r in zip(PIN,(p,q))},
         root_overlap_after_text_math_mask=len(p[2]&q[2]),fit=score(p[1],q[2]),held=score(q[1],p[2]),
         source_sha256={f:digest(root/f) for f in PIN},fit_admitted=False,
         scope='cross-author reference pairing from local prose with both references cited; train IDs only; no proof validity inference')
def check():
    p=dict(contents=['It follows from [[Lemma A|very secret title]] that every finite field has this property.',
        'This other equality now follows from [[Lemma B|another hidden title]] in the quotient.'],
        refs=['Lemma A','Lemma B'],ref_ids=[2,3])
    t=references(None,p,WIKI)
    assert set(t)=={2,3} and 'secret' not in t[2] and 'hidden' not in t[3]
    assert not references(None,dict(p,refs=['Lemma A']),WIKI)
    assert metric(('a','b'),('a','b'),2)==1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
