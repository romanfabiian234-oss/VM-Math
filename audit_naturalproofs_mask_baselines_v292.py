"""Diagnose reference-pair lexical dependence, not an independent model evaluation."""
import argparse,re
from collections import Counter
from pathlib import Path
from audit_naturalproofs_anchors_v289 import PIN,one,metric
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
RX=re.compile(r'^[a-z]$')
def masks(x,mode):
    if mode=='alphabetic_words':return tuple(y for y in x if y.isalpha() and len(y)>1)
    if mode=='drop_word_forms':return tuple(y if y.isdecimal() or len(y)==1 else 'WORD' for y in x)
    if mode=='literal':return x
    raise ValueError(mode)
def score(rows,seen):
    roots=set();stats=Counter()
    for _,(k,g,r) in sorted(rows.items()):
        if k in seen or k in roots:continue
        roots.add(k)
        u,v,a,b=r
        d=metric(u,a,1)+metric(v,b,1)-metric(u,b,1)-metric(v,a,1)
        hard=abs(d)<=.02+1e-9 # invariant to swapping citation-side labels
        for mode in ('literal','alphabetic_words','drop_word_forms'):
            x,y,p,q=map(lambda t:masks(t,mode),r)
            for n in (1,2):
                w=metric(x,p,n)+metric(y,q,n)-metric(x,q,n)-metric(y,p,n)
                for tag in ('all','low_margin') if hard else ('all',):
                    pool=f'{tag} {mode} {n}'
                    stats[pool+' rows']+=1
                    stats[pool+' wins']+=int(w>1e-9)
                    stats[pool+' ties']+=int(abs(w)<=1e-9)
    return dict(stats)
def run(root):
    a,b=[one(root/f) for f in PIN]
    return dict(fit=score(a[1],b[2]),held=score(b[1],a[2]),fit_admitted=False,
                source_sha256={f:digest(root/f) for f in PIN},
                scope='old matched panel source diagnosis only; low-margin slice independent of citation-side assignment')
def check():
    assert masks(('x','is','2','>','y'),'alphabetic_words')==('is',)
    assert masks(('x','is','2','>','y'),'drop_word_forms')==('x','WORD','2','>','y')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--source',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    a.add_argument('--threads',type=int,choices=(1,),required=True);q=a.parse_args();check();atomic(q.out,run(q.source))
