import argparse,re,tarfile
from collections import Counter,defaultdict
from hashlib import md5
from pathlib import Path
from audit_leandojo_exports_v281 import array_items,check_source,connected,hashtext,norm,SHAPE
from audit_leandojo_premise_provenance_v284 import candidate,proof_goal
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
MD5='1c7c4727e6d94ba79994408efe5f73dd'
NAME=re.compile(r"^[a-z][0-9_'₀-₉]*$")
def skeleton(s):
    labels={};out=[]
    for a in SHAPE.findall(s):
        if NAME.fullmatch(a):
            if a not in labels:labels[a]='$'+str(len(labels))
            a=labels[a]
        out.append(a)
    return hashtext(repr(tuple(out)))
def one(p):
    found=False
    with tarfile.open(p,'r|gz') as z:
        for m in z:
            name=m.name.removeprefix('./')
            if not name.endswith('/novel_premises/train.json') or name.count('/')!=2:continue
            if not m.isfile() or not 0<m.size<=950<<20 or found:raise ValueError('archive')
            found=True
            for r in array_items(z.extractfile(m)):
                if r.get('url')=='https://github.com/leanprover-community/mathlib4' and isinstance(r.get('traced_tactics'),list):
                    yield r
    if not found:raise ValueError('no author train')
def obligation(r):
    t=r['traced_tactics']
    if len(t)<2 or not connected(t) or norm(t[-1]['state_after'])!='no goals':return
    root=proof_goal(t[0]['state_before'])
    if not root:return
    out=[]
    for x in t:
        q=candidate(x)
        if q and q[0]!=r['file_path']:
            after=proof_goal(x['state_after'])
            if after:out.append((q[1],skeleton(q[2]+' § '+after)))
    return skeleton(root),out
def run(old,new):
    check_source(old)
    h=md5(usedforsecurity=False)
    with new.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    if h.hexdigest()!=MD5:raise ValueError('new published digest')
    names=set();files=set();premises=set();goals=set();steps=set();commits=defaultdict(set)
    for r in one(old):
        names.add(r['full_name']);files.add(r['file_path']);commits['old'].add(r['commit'])
        for x in r['traced_tactics']:
            a=x.get('annotated_tactic')
            if isinstance(a,list) and len(a)==2 and isinstance(a[1],list):
                premises.update(i['full_name'] for i in a[1] if isinstance(i,dict) and i.get('full_name'))
        x=obligation(r)
        if x:goals.add(x[0]);steps.update(k for _,k in x[1])
    strict=set();sfiles=set();c=Counter();subj=Counter()
    for r in one(new):
        n,f=r['full_name'],r['file_path'];commits['new'].add(r['commit']);c['train records']+=1
        if n in names:continue
        c['novel theorem name']+=1
        y=obligation(r)
        if not y or not y[1]:continue
        c['and recorded obligations']+=1
        g,u=y
        if g in goals:continue
        novel=[(a,k) for a,k in u if k not in steps]
        if not novel:continue
        c['and new simplified goal and transition']+=1
        if f not in files:c['also novel source file']+=1
        if any(a not in premises for a,k in novel):
            c['also novel cited lemma name']+=1
            if f not in files:
                strict.add((n,g));sfiles.add(f);subj[f.split('/')[1]]+=1
    return dict(counts=dict(c),older_theorem_names=len(names),older_files=len(files),strict_roots=len(strict),
       strict_files=len(sfiles),strict_subjects=dict(subj),commits={k:sorted(v) for k,v in commits.items()},
       strict_seal=hashtext(repr(sorted(strict))),archive_sha256=[digest(old),digest(new)],fit_admitted=False,
       scope='author TRAIN only, chronology and heuristic syntactic dedup, not an independent or kernel-verified fit')
def check():
    assert skeleton('f x = g y § f y = g x')==skeleton('h u = k v § h v = k u')
    assert skeleton('f x = g y § f y = g x')!=skeleton('f x = g y § f x = g y')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,run(a.old,a.new))
