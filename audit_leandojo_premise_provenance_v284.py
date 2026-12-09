"""Exact annotated premise provenance and retrieval baseline; not tactic legality."""
import argparse, json, re,tarfile
from collections import Counter,defaultdict
from functools import lru_cache
from pathlib import Path
from audit_leandojo_exports_v281 import check_source, connected, hashtext, norm,select,valid,SHAPE
from audit_leandojo_order_contrast_v283 import HELD,SOURCE
from audit_formalgeo_proof_source_v266 import digest
from experiment_queue import atomic
P='leandojo_benchmark_4/corpus.jsonl'
TA=re.compile(r'apply\s+<a>[^<>]+</a>')
DECL=re.compile(r'\b(?:theorem|lemma)\s+[^\s:(\[{]+\s*')
def corpus(p):
    out={}
    with tarfile.open(p,'r|gz') as z:
        for m in z:
            if m.name!=P:continue
            if not m.isfile() or not 0<m.size<90<<20:raise ValueError('corpus size')
            f=z.extractfile(m)
            while (line:=f.readline(8<<20)):
                if not line.endswith(b'\n') and len(line)==8<<20:raise ValueError('line cap')
                r=json.loads(line)
                k=r['path']
                if k in out:raise ValueError('duplicate file')
                keep={}
                for a in r['premises']:
                    x=a['code']
                    g=DECL.search(x)
                    if g is None:continue
                    s=norm(x[g.end():])
                    if ':=' in s:s=s.split(':=',1)[0].strip()
                    if 5<=len(s)<=750:keep[a['full_name']]=s
                out[k]=(tuple(r['imports']),keep)
            break
    if not out:raise ValueError('corpus')
    return out
def proof_goal(q):
    if not isinstance(q,str) or q.count('⊢')!=1:return
    goal=norm(q.split('⊢')[1])
    if 5<=len(goal)<=430:return goal
def candidate(t):
    g=proof_goal(t['state_before']);a=proof_goal(t['state_after'])
    if not g or not a or g==a:return
    ann=t.get('annotated_tactic')
    if not isinstance(ann,list) or len(ann)!=2 or not isinstance(ann[1],list) or len(ann[1])!=1:return
    if not TA.fullmatch(ann[0].strip()):return
    x=ann[1][0]
    return x['def_path'], x['full_name'], g
def metric(g,s):
    a=set(SHAPE.findall(g));b=set(SHAPE.findall(s))
    return len(a&b)/max(1,len(a|b))
def collect(p):
    check_source(p);lib=corpus(p)
    @lru_cache(maxsize=256)
    def imports(f):
        pending=[f];found=set()
        while pending:
            k=pending.pop()
            for v in lib.get(k,((),{}))[0]:
                if v in found:continue
                found.add(v);pending.append(v)
        return found
    used_fit=set();pairs=defaultdict(dict); seen_fit=set(); coverage=defaultdict(Counter)
    for _,rows in select(p,SOURCE):
        for n,f,t,_ in valid(rows):
            d=f.split('/')[1];hold=d in HELD;tag=d if hold else 'fit'
            if not hold:
                for x in t:
                    a=x.get('annotated_tactic')
                    if isinstance(a,list) and len(a)==2 and isinstance(a[1],list):
                        used_fit.update((s.get('def_path'),s.get('full_name')) for s in a[1] if isinstance(s,dict))
            if len(t)<2 or not connected(t) or norm(t[-1]['state_after'])!='no goals':continue
            for x in t:
                item=candidate(x)
                if not item:continue
                sf,lemma,g=item;coverage[tag]['author exact apply with intermediate']+=1
                if sf==f or sf not in imports(f):continue
                same=lib.get(sf,((),{}))[1]
                s=same.get(lemma)
                if not s:continue
                coverage[tag]['author imported declaration known']+=1
                if not hold:seen_fit.add(hashtext(g))
                pool=[]
                for alt,q in same.items():
                    if alt==lemma or q==s or alt.count('.')!=lemma.count('.'):continue
                    if abs(len(q)-len(s))>max(8,len(s)//5):continue
                    pool.append((alt,q))
                if not pool:continue
                alt,q=min(pool,key=lambda x:hashtext(repr((n,g,x[0]))))
                pairs[tag].setdefault((n,hashtext(g),sf,lemma),(f,s,alt,q,g))
                break
    return lib,used_fit,pairs,seen_fit,coverage
def audit(p):
    lib,used_fit,pairs,seen_fit,coverage=collect(p)
    score={}; roots={}; unique={}
    for d,b in pairs.items():
        exists=defaultdict(set)
        for (n,key,sf,lemma),(f,s,alt,q,g) in sorted(b.items()):
            if d!='fit' and key in seen_fit: continue
            if (g,s,q) in exists['dedup']:continue
            exists['dedup'].add((g,s,q))
            novel=(sf,lemma) not in used_fit
            for mode in ('all','novel_gold') if novel and d!='fit' else ('all',):
                k=d+'/'+mode
                c=score.setdefault(k,Counter());c['rows']+=1
                roots.setdefault(k,set()).add(n)
                unique.setdefault(k,set()).add(f)
                for nm,a,z in (('statement_token_jaccard',metric(g,s),metric(g,q)),
                               ('shorter_declaration',-len(s),-len(q))):
                    c[nm+'_correct']+=int(a>z+1e-12);c[nm+'_tied']+=int(abs(a-z)<=1e-12)
    return dict(coverage={k:dict(v) for k,v in coverage.items()},
        scores={k:{**v,'roots':len(roots[k]),'files':len(unique[k])} for k,v in score.items()},
        corpus_files=len(lib),fit_recorded_unique_premise_ids=len(used_fit),input_sha256=digest(p),fit_admitted=False,
        scope='TRAIN-only subject holdout reference-pair diagnostic; imports not proof applicability')
def check():
    t=dict(state_before='α : Type\n⊢ x = y + z',state_after='⊢ x = z + y',
       annotated_tactic=['apply <a>P</a>',[dict(def_path='Mathlib/A.lean',full_name='N.P')]])
    assert candidate(t)==('Mathlib/A.lean','N.P','x = y + z')
    assert candidate(dict(t,annotated_tactic=['foo <a>P</a>',[{}]])) is None
    assert metric('a+b','a+b')==1.
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,audit(a.source))
