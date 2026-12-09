"""Fixed formal conclusion baseline on V284's existing reference pairs."""
import argparse,re
from collections import Counter,defaultdict
from pathlib import Path
from audit_leandojo_premise_provenance_v284 import collect,metric
from audit_leandojo_exports_v281 import SHAPE
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
START={'(':')','[':']','{':'}','⟨':'⟩','⦃':'⦄','⟦':'⟧'}
def conclusion(s):
    st=[]
    for i,x in enumerate(s):
        if x in START:st.append(START[x])
        elif x in START.values():
            if not st or st.pop()!=x:return
        elif x==':' and not st and not s[i+1:].startswith('='):
            return s[i+1:].strip()
def window_score(a,b,size):
    g=SHAPE.findall(a);h=SHAPE.findall(b)
    grams=lambda s:set(zip(*(s[i:] for i in range(size))))
    x=grams(g);y=grams(h)
    return len(x&y)/max(1,len(x|y))
def audit(p):
    _lib,cited,pairs,seen,_coverage=collect(p)
    sc=defaultdict(Counter)
    for d,rows in pairs.items():
        if d=='fit':continue
        dedup=set()
        for (n,key,sf,gold),(f,s,alt,q,g) in sorted(rows.items()):
            if key in seen or (g,s,q) in dedup:continue
            dedup.add((g,s,q))
            a,z=conclusion(s),conclusion(q)
            for k in {'all',d}|({'citation_novel'} if (sf,gold) not in cited else set()):
                x=sc[k];x['rows']+=1
                x['both_conclusions_extracted']+=int(bool(a and z))
                methods=[('full_statement_jaccard',metric(g,s),metric(g,q))]
                if a and z:
                    methods.extend([('conclusion_jaccard',metric(g,a),metric(g,z)),
                          ('conclusion_bigrams',window_score(g,a,2),window_score(g,z,2)),
                          ('conclusion_exact',float(g==a),float(g==z))])
                else:
                    methods.extend([(nm,metric(g,s),metric(g,q)) for nm in
                                       ('conclusion_jaccard','conclusion_bigrams','conclusion_exact')])
                for m,y,w in methods:
                    x[m+'_correct']+=int(y>w+1e-12);x[m+'_ties']+=int(abs(y-w)<=1e-12)
    return dict(scores={k:dict(v) for k,v in sc.items()},input_sha256=digest(p),fit_admitted=False,
        scope='fixed theorem-conclusion comparison on already seen V284 reference pairs; not an independent test')
def check():
    assert conclusion('(x : Nat) (p : x = 0) : x + 0 = x')=='x + 0 = x'
    assert not conclusion('(x : Nat] : x = x')
    assert window_score('a + b','a + b',2)==1.
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
