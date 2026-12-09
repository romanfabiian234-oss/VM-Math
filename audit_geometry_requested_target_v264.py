"""Geometry3K author-text plus author-diagram separation; archive TEST is not opened."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import sha256
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile
from experiment_queue import atomic
PIN={'logic_forms.zip':'264cd7316056d7ee57171b57397e3555c97e40d648a4e901db7baec59423665d',
'val.zip':'67b1b0a9b424cb5e6634d20a6494a554c529156a6cfd0492c636e047e13f314a',
'train.zip':'e12ee4d2ad85117a4d4279ce46917ac5f2a3aaa2266d4413118b6087a151a95b'}
ANGLE=r'MeasureOf\(Angle\(([A-Z](?:,[A-Z],[A-Z])?)\)\)'
LENGTH=r'LengthOf\(Line\(([A-Z],[A-Z])\)\)'
FIND=re.compile(r'Find\(('+ANGLE+'|'+LENGTH+r')\)')
NUM=re.compile(r'[+-]?\d+(?:\.\d+)?')
ROOT=re.compile(r'^(.+?\.pdf)\s+page\s+\d+(?:\s.*)?$',re.I)
def sh(b):return sha256(b).hexdigest()
def digest(p):
    h=sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(1<<20),b''):h.update(x)
    return h.hexdigest()
def obj(f):
    f=re.sub(r'\s+','',f)
    if m:=re.fullmatch(ANGLE,f):
        p=m[1].split(',')
        return ('angle',','.join(min(tuple(p),tuple(reversed(p)))))
    if m:=re.fullmatch(LENGTH,f):
        return ('length',','.join(sorted(m[1].split(','))))
    raise ValueError('object')
def label(r):
    i='ABCD'.index(r['answer'])
    if len(r['answer'])!=1:raise ValueError('choice')
    s=r['compact_choices'][i];s=re.sub(r'(?:\^\\circ|\^\{\\circ\}|°)$','',s).strip()
    if not NUM.fullmatch(s):raise ValueError('nonliteral')
    return Fraction(s)
def known(forms,kind):
    d=defaultdict(set)
    for f in forms:
        m=re.fullmatch(r'Equals\((.+),([+-]?\d+(?:\.\d+)?)\)',re.sub(r'\s+','',f))
        if not m:continue
        try:k,v=obj(m[1]),Fraction(m[2])
        except ValueError:continue
        if k[0]==kind:d[k].add(v)
    return d
def chapter(s):
    m=ROOT.fullmatch(s.strip())
    return m[1].casefold() if m else None
def audit(root,identify_chapter=chapter,expanded=False):
    assert all(digest(root/n)==h for n,h in PIN.items())
    with ZipFile(root/'logic_forms.zip') as z:
        t=json.loads(z.read('logic_forms/text_logic_forms_annot.json'))
        d=json.loads(z.read('logic_forms/diagram_logic_forms_annot.json'))
    assert len(t)==len(d)==3002
    allrows={}; shared={}
    for s,n in [('train',2101),('val',300)]:
        m={}; c=Counter(); pairs=defaultdict(list)
        with ZipFile(root/(s+'.zip')) as z:
            paths=[x for x in z.namelist() if re.fullmatch(s+r'/\d+/data\.json',x)]
            assert len(paths)==n
            for path in paths:
                r=json.loads(z.read(path));i=str(r['id']);assert r['data_type']==s and path.split('/')[1]==i and i not in m
                tx=t[i]['text_logic_forms']; dg=d[i]['diagram_logic_forms']
                c['rows']+=1
                join=bool(r['annot_id']==t[i]['annot_id']==d[i]['annot_id'])
                if not join:c['annotation_id_mismatch']+=1
                book=identify_chapter(r['source'])
                if book is None:c['unrecognized_source_root']+=1
                im=sh(z.read(path.rsplit('/',1)[0]+'/img_diagram.png'))
                q=' '.join(r['problem_text'].casefold().split());m[i]=(book,im,q)
                fs=[f for f in tx if re.sub(r'\s+','',f).startswith('Find(')]
                if not join or len(fs)!=1:continue
                w=FIND.fullmatch(re.sub(r'\s+','',fs[0]))
                if not w:continue
                try:k=obj(w[1]); a=label(r)
                except (ValueError,TypeError,IndexError,KeyError):continue
                c['explicit_named_scalar_query']+=1;c[k[0]+'_query']+=1
                tv=known(tx,k[0]); dv=known(dg,k[0])
                if k in tv:
                    c['given_in_text']+=1
                    continue
                if k in dv:
                    if dv[k]=={a}:c['direct_diagram_value_gold_exact']+=1
                    else:c['direct_diagram_conflicts_or_scaled']+=1
                    continue
                if dv:c['other_named_numeric_values_in_diagram']+=1
                if dv and book:pairs[(book,im)].append((k,a,q,i))
        ps=[]; roots=set(); sources=Counter()
        for (book,im),vs in pairs.items():
            good=[(x[3],y[3],x[0][0],x[1]<y[1]) for x,y in combinations(vs,2)
                  if x[0][0]==y[0][0] and x[0]!=y[0] and x[1]!=y[1] and x[2]!=y[2]]
            if good:
                c['same_diagram_distinct_named_query_groups']+=1;c['same_diagram_distinct_pairs']+=len(good)
                roots.add(book);ps.extend(good); sources[book]+=1
        c['chapters_with_strict_pairs']=len(roots)
        allrows[s]=m;shared[s]=dict(counts=dict(c),seal=sh(repr(sorted(ps)).encode()))
        if expanded:
            shared[s]['strict_diagram_groups_per_chapter']=dict(sources)
            shared[s]['all_rows_per_chapter']=dict(Counter(x[0] or 'unresolved' for x in m.values()))
    fit=allrows['train'];held=allrows['val']
    b={x[0] for x in fit.values() if x[0]}; im={x[1] for x in fit.values()}; q={x[2] for x in fit.values()}
    return dict(splits=shared,
      val_book_chapter_reuse=sum(v[0] in b for v in held.values()),
      val_exact_diagram_reuse=sum(v[1] in im for v in held.values()),
      val_exact_question_reuse=sum(v[2] in q for v in held.values()),
      fit_admitted=False,sha256=PIN,
      scope='author formal descriptions and multiple choice key alignment only; no visual model or theorem replay')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    assert obj('MeasureOf(Angle(A,B,C))')==obj('MeasureOf(Angle(C,B,A))')
    assert obj('LengthOf(Line(Y,X))')==('length','X,Y')
    atomic(a.out,audit(a.source))
