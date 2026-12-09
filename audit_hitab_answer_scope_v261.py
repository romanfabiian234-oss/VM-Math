"""Qualify source-disjoint paired math questions using author formulas, never formula evaluation by Excel."""
import argparse,ast,hashlib,json,re
from collections import Counter,defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import combinations
from operator import add,sub,mul,truediv
from pathlib import Path
from zipfile import ZipFile
from experiment_queue import atomic
PIN={
 'train_samples.jsonl':'25a3d58025bbf69322b2caa0b28a565e9c2db6aa61a1541d97c5d3f2ecc1d0fd',
 'dev_samples.jsonl':'567530ce270422d1f1bde767a732f5cb44ef2c717eacdfe43cb3ca6f990c2475',
 'tables.zip':'c26f72f4a318c2a1a2c177f17d7cbc27db9e0bb4d30f0a7f53c037b0a15770b5',
 'LICENSE':'c536073ff6d5f6317f7eef4163aa7cf01f7a5b0f0a7a38f4a5fd187c605bd38b'}
FORM=re.compile(r'=[A-Z0-9+\-*/() ]{3,60}')
ADDR=re.compile(r'[A-Z]{1,3}[1-9]\d{0,3}')
COORD=re.compile(r'\((\d+), (\d+)\)')
OPS={ast.Add:add,ast.Sub:sub,ast.Mult:mul,ast.Div:truediv}
NUM=re.compile(r'[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?')
QMARK={'diff':r'\b(?:difference between|how (?:much|many) (?:more|less|fewer|higher|lower))\b',
 'sum':r'\b(?:sum of|combined|in total|total (?:number|amount))\b',
 'div':r'\b(?:ratio|per|times as|what (?:share|percentage|percent|fraction))\b'}
def sha(b):return hashlib.sha256(b).hexdigest()
def norm(s):return ' '.join(str(s).casefold().split())
def ratio(x):return Fraction(str(x).strip().replace(',',''))
def plan(row,raw):
    a=row['aggregation']
    if not isinstance(a,list) or not a or len(a)>2 or any(k not in QMARK for k in a):raise ValueError('op')
    ans=row['answer']; formulas=row['answer_formulas']; mp=row['reference_cells_map']
    if len(ans)!=1 or len(formulas)!=1 or not FORM.fullmatch(formulas[0]):raise ValueError('shape')
    q=norm(row['question'])
    compatible=bool(re.search(QMARK[a[-1]],q))
    src=ast.parse(formulas[0][1:].strip(),mode='eval').body
    coords=set(); atoms=[]; values=[]
    exact=row['linked_cells']['quantity_link']['[ANSWER]']
    def get(x):
        if isinstance(x,ast.Name) and ADDR.fullmatch(x.id):
            s=mp[x.id]; i,j=map(int,COORD.fullmatch(s).groups())
            if i<raw['top_header_rows_num'] or j<raw['left_header_columns_num']:raise ValueError('header')
            literal=str(raw['texts'][i][j]).strip()
            if not NUM.fullmatch(literal):raise ValueError('literal')
            checked=ratio(literal)
            if checked!=ratio(exact[s]):raise ValueError('annotation discrepancy')
            coords.add((i,j));values.append(checked)
            return checked
        if isinstance(x,ast.BinOp) and type(x.op) in OPS:
            atoms.append(type(x.op).__name__)
            return OPS[type(x.op)](get(x.left),get(x.right))
        raise ValueError('nonliteral AST')
    y=get(src)
    if len(coords)<2 or len(atoms)>2 or len(coords)!=len(exact) or y!=ratio(ans[0]):
        raise ValueError('not exact derivation')
    return tuple(atoms),frozenset(coords),y,compatible
def inspect(root):
    assert all(sha((root/f).read_bytes())==h for f,h in PIN.items())
    split={s:[json.loads(line,parse_float=Decimal) for line in (root/f'{s}_samples.jsonl').read_bytes().splitlines() if line.strip()] for s in ('train','dev')}
    assert [len(split[s]) for s in ('train','dev')]==[7417,1671]
    cache={}
    with ZipFile(root/'tables.zip') as z:
        for r in split['train']+split['dev']:
            k=r['table_id']
            if not re.fullmatch(r'[\w-]+',k):raise ValueError('id')
            if k not in cache:cache[k]=json.loads(z.read(f'tables/raw/{k}.json'),parse_float=Decimal)
    def rootkey(r):
        return r['table_source'],norm(cache[r['table_id']]['title'])
    roots={rootkey(r) for r in split['train']};fitq={norm(r['question']) for r in split['train']}
    table_fingerprints={k:sha(json.dumps([[norm(c) for c in row] for row in v['texts']],separators=(',',':')).encode()) for k,v in cache.items()}
    train_tabs={table_fingerprints[r['table_id']] for r in split['train']}
    res={}
    for s,rr in split.items():
        c=Counter();groups=defaultdict(list);seen=set()
        for r in rr:
            c['rows']+=1
            k=r['table_id']; q=norm(r['question'])
            if s=='dev' and (rootkey(r) in roots or q in fitq or table_fingerprints[k] in train_tabs):c['overlap']+=1;continue
            try:
                op,co,answer,compatible=plan(r,cache[k])
            except (ValueError,KeyError,IndexError,AttributeError,TypeError,SyntaxError,ZeroDivisionError):continue
            c['exact_annotated_math']+=1; c['exact_multi_step']+=int(len(op)>1)
            if not compatible:continue
            c['question_operation_surface_guard']+=1
            if (k,q) in seen:continue
            seen.add((k,q))
            groups[k].append((op,co,answer,r['id'],r['sentence_id']))
        seals=[]; titles=set()
        for k,g in groups.items():
            good=[]
            for (op1,co1,a1,id1,s1),(op2,co2,a2,id2,s2) in combinations(g,2):
                if op1==op2 and co1!=co2 and a1!=a2 and s1!=s2:good.append((id1,id2,len(op1),a1<a2))
            if good:
                c['strict_pair_tables']+=1;c['strict_pairs']+=len(good)
                titles.add(norm(cache[k]['title']))
                c['strict_multistep_pairs']+=sum(v[2]>1 for v in good)
                seals.extend(good)
        c['strict_distinct_titles']=len(titles)
        res[s]={'counts':dict(c),'seal':sha(repr(sorted(seals)).encode())}
    return dict(counts=res,source_sha=PIN,official_test_opened=False,fit_admitted=False,
                scope='aggregate source gate; no question correctness certification or independently scored model')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args()
    assert (not FORM.fullmatch('=SUM(A1:A2)')) and FORM.fullmatch('=F6/(F6+H6)')
    atomic(a.out,inspect(a.source))
