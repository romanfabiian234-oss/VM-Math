"""Inspect author train/dev only, and reject reused filings before any model work."""
import argparse, hashlib, json, re
from pathlib import Path
from zipfile import ZipFile
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from operator import add, sub, mul, truediv
from experiment_queue import atomic
PIN='d764271fae60d81b62e6d58dfc481807ebc8cfbcd633811241723c4a2101072a'
FIN={'train':'49f237eb9779b569473b26b08048867d04635a7cc39ad6a7a5664c55bb428db6',
'dev':'a847fb7e0d61a3125a1e2909852df6b89f1ee64d2c5ff1bf689e332214deee51',
'test':'831dbfb2e785dbc227f895ce3f24046433467aec67b09db2bd6ac7692a8a30dc'}
TAT={'train':'2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69',
'dev':'8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5'}
FILING=re.compile(r'(?:Single_|Double_)?([^/]+)/([0-9]{4})/page_([0-9]+)\.pdf(?:-[0-9]+)?',re.I)
STEP=re.compile(r'(add|subtract|multiply|divide)\(\s*([^,\s()]+),\s*([^,\s()]+)\s*\)')
OPS=dict(add=add,subtract=sub,multiply=mul,divide=truediv)
LIT=re.compile(r'[+-]?\d+(?:\.\d+)?')
CELL=re.compile(r'\s*\$?\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*')
def sha(b):
    return hashlib.sha256(b).hexdigest()
def read(root,prefix,split,expect):
    raw=(root/f'{prefix}-{split}.json').read_bytes()
    if sha(raw)!=expect:raise ValueError('incorrect reference digest')
    return json.loads(raw,parse_float=Decimal)
def norm(s):
    return ' '.join(str(s).casefold().split())
def doc(i):
    m=FILING.fullmatch(i)
    if not m:raise ValueError('undocumented identifier')
    k,y,p=m.groups()
    return (k.casefold(),y),(k.casefold(),y,int(p))
def table(t):
    return sha(json.dumps([[norm(c) for c in r] for r in t],separators=(',',':')).encode())
def cell_values(t):
    values=defaultdict(list)
    for i,row in enumerate(t):
        if not i:continue
        for j,s in enumerate(row):
            if j and (m:=CELL.fullmatch(str(s))):
                values[Fraction(m[1].replace(',',''))].append((i,j))
    return values
def local_one(s,a,cells):
    m=STEP.fullmatch(s)
    if not m:raise ValueError('not one step')
    op,x,y=m.groups()
    if not all(LIT.fullmatch(z) for z in (x,y)):raise ValueError('not physical-only literals')
    x,y=Fraction(x),Fraction(y)
    if x==y or len(cells.get(x,()))!=1 or len(cells.get(y,()))!=1:raise ValueError('not unique')
    exact=OPS[op](x,y)
    if exact!=Fraction(a):raise ValueError('not exact stored answer')
    return op,x,y,exact
def audit(a):
    assert sha(a.archive.read_bytes())==PIN
    with ZipFile(a.archive) as z:
        conv={s:json.loads(z.read('data/'+s+'.json'),parse_float=Decimal) for s in ('train','dev')}
    assert [len(conv[s]) for s in ('train','dev')]==[3037,421]
    references={}; skipped_fin_ids=0
    for k,d in FIN.items():
        rr=read(a.refs,'fin',k,d)
        filings=set();pages=set();tabs=set();qs=set()
        for r in rr:
            try:
                f,p=doc(r['id']);filings.add(f);pages.add(p)
            except ValueError:skipped_fin_ids+=1
            tabs.add(table(r['table']))
            if r.get('qa',{}).get('question'):qs.add(norm(r['qa']['question']))
        references[k]=(filings,pages,tabs,qs)
    tat_tables=set();tat_qs=set()
    for k,d in TAT.items():
        for r in read(a.refs,'tat',k,d):
            tat_tables.add(table(r['table']['table']))
            tat_qs.update(norm(q['question']) for q in r['questions'])
    train_filings={doc(r['id'])[0] for r in conv['train']}
    result={}
    for k,rows in conv.items():
        c=Counter(); eligible_filings=set(); eligible_seal=[]
        for r in rows:
            c['source']+=1
            f,p=doc(r['id']);t=table(r['table']);n=r['annotation']
            qs={norm(q) for q in n['dialogue_break']}
            original={norm(r[s]['question']) for s in ('qa','qa_0','qa_1') if s in r}
            shared=False
            for split,(ff,pp,tt,qq) in references.items():
                if f in ff:c['filing_overlap_fin_'+split]+=1;shared=True
                if p in pp:c['page_overlap_fin_'+split]+=1;shared=True
                if t in tt:c['table_overlap_fin_'+split]+=1;shared=True
                if (original|qs)&qq:c['question_overlap_fin_'+split]+=1;shared=True
            if t in tat_tables or (original|qs)&tat_qs:c['exact_overlap_tat']+=1;shared=True
            if f in train_filings and k=='dev':c['filing_overlap_conv_train']+=1;shared=True
            if not shared:c['not_excluded_by_known_exact_overlap']+=1
            split,programs,answers,questions=(n[s] for s in ('qa_split','turn_program','exe_ans_list','dialogue_break'))
            if not len(split)==len(programs)==len(answers)==len(questions) or set(split)!={0,1}:continue
            c['two_authored_question_branches']+=1
            i,j=(max(i for i,v in enumerate(split) if v==v0) for v0 in (0,1))
            if norm(questions[i])==norm(questions[j]):continue
            try:
                cells=cell_values(r['table'])
                u,v=(local_one(programs[m],answers[m],cells) for m in (i,j))
                if u[0]!=v[0] or u[3]==v[3] or set(u[1:3])==set(v[1:3]):continue
            except (ValueError,TypeError,ZeroDivisionError):continue
            c['same_op_different_exact_branch_outputs']+=1
            if shared:continue
            c['strict_unexcluded_branch_pairs']+=1;eligible_filings.add(f)
            eligible_seal.append((sha(r['id'].encode()),u[0],u[3]<v[3]))
        c['strict_unexcluded_branch_filings']=len(eligible_filings)
        result[k]={'counts':dict(c),'seal':sha(repr(sorted(eligible_seal)).encode())}
    return dict(archive_sha=PIN,finqa_sha=FIN,tat_sha=TAT,skipped_fin_ids=skipped_fin_ids,result=result,fit_admitted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for key in ('archive','refs','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    assert doc('Double_HII/2017/page_104.pdf')==(('hii','2017'),('hii','2017',104))
    assert local_one('divide(9, 3)',3,{9:[(1,1)],3:[(1,2)]})[-1]==3
    atomic(a.out,audit(a))
