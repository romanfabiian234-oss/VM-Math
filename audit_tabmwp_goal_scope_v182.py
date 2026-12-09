"""Pinned TabMWP same-table/different-goal data admission; aggregates only."""
import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re

from experiment_queue import atomic

SOURCE='5a1a52214521590b075f545b76a4f5ce666345e3'
SHA={'train':'63e57d9a212740f080d4e08657d7aeda3d9f95b26c74a1bdfd9c576846d9b828',
     'dev':'e20fa61be57f66fb574c7fe97e8ef958d8589bfe10371947d7214ac3bf51e904'}
SIZE={'train':23059,'dev':7686}
OPS={ast.Add:('+',lambda a,b:a+b),ast.Sub:('-',lambda a,b:a-b),
     ast.Mult:('*',lambda a,b:a*b),ast.Div:('/',lambda a,b:a/b)}
NUM=re.compile(r'-?[0-9]+(?:[.][0-9]+)?')
EXPR=re.compile(r'[0-9.()+*/ -]{1,128}')
TRANS=str.maketrans({'×':'*','÷':'/','−':'-','–':'-','$':'',',':'',' ':' '})
MIN_TRAIN=80; MIN_DEV=24

def norm(s):return ' '.join(s.casefold().split())

def number(raw):
    t=raw.translate(TRANS).strip()
    return Fraction(t) if NUM.fullmatch(t) and len(t)<=14 else None

def table(lines):
    return tuple(tuple(norm(c) for c in line.split('|')) for line in lines.splitlines() if line.strip())

def source_split(root,split):
    raw=(root/(split+'.json')).read_bytes()
    if sha256(raw).hexdigest()!=SHA[split]:raise ValueError('source digest')
    data=json.loads(raw)
    if len(data)!=SIZE[split]:raise ValueError('source row count')
    return data

def verified(row):
    if row['ques_type']!='free_text':return 'not_free_text',None
    answer=number(row['answer'])
    if answer is None:return 'unsupported_answer',None
    cells=defaultdict(list)
    tt=table(row['table'])
    if not tt:return 'empty_table',None
    for i,line in enumerate(tt):
        for j,c in enumerate(line):
            v=number(c)
            if v is not None:cells[v].append((i,j))
    lines=[line.translate(TRANS).strip() for line in row['solution'].splitlines() if '=' in line]
    if not 1<=len(lines)<=6:return 'unsupported_equation_count',None
    expressions=[]; expanded=[]; values=[]; used=set()
    def ast_plan(node,src,local):
        if isinstance(node,ast.Constant):
            v=number(ast.get_source_segment(src,node) or '')
            if v is None:raise ValueError('invalid number')
            candidates=[('cell',i,j) for i,j in cells[v]]+[('prior',i) for i,x in enumerate(values) if x==v]
            if len(candidates)!=1:raise ValueError('not unique')
            q=candidates[0]
            if q[0]=='prior':
                local.add(q[1])
                return v, expanded[q[1]]
            return v,q
        if not isinstance(node,ast.BinOp) or type(node.op) not in OPS:raise ValueError('unsupported expression')
        sym,op=OPS[type(node.op)]
        x,l=ast_plan(node.left,src,local);y,r=ast_plan(node.right,src,local)
        if sym in ('+','*') and r<l:l,r=r,l
        return op(x,y),(sym,l,r)
    try:
        for line in lines:
            src,at=map(str.strip,line.split('='))
            if at.endswith('.'):at=at[:-1]
            target=number(at)
            if target is None or not EXPR.fullmatch(src):return 'unsupported_equation_syntax',None
            local=set()
            v,p=ast_plan(ast.parse(src,mode='eval').body,src,local)
            if v!=target:return 'wrong_annotated_arithmetic',None
            used.update(local)
            if len(expanded)>5:return 'too_deep',None
            values.append(v);expanded.append(p);expressions.append(p)
    except (ValueError,SyntaxError,ZeroDivisionError,RecursionError,TypeError):
        return 'nonunique_or_unattributed_operands',None
    if values[-1]!=answer:return 'final_answer_mismatch',None
    if used!=set(range(len(values)-1)):return 'orphan_annotated_steps',None
    def visit(p):
        if p[0]=='cell':return 0,{p[1:]}
        d,l=visit(p[1]); e,r=visit(p[2]);return 1+d+e,l|r
    step, support=visit(expanded[-1])
    if not 2<=step<=6:return 'not_two_to_six_ops',None
    return None,(tt,answer,expanded[-1],support,step)

def census(root):
    train=source_split(root,'train');dev=source_split(root,'dev')
    seen={table(r['table']) for r in train.values()}
    text_seen={norm(r['question']) for r in train.values()}
    out={}
    for split,data in [('train',train),('dev',dev)]:
        bad=Counter(); groups=defaultdict(list); all_tables=Counter(table(r['table']) for r in data.values())
        for k,r in sorted(data.items()):
            if split=='dev' and table(r['table']) in seen: bad['exact_train_table_overlap']+=1;continue
            if split=='dev' and norm(r['question']) in text_seen:bad['exact_train_question_overlap']+=1;continue
            why,x=verified(r)
            if x is None: bad[why]+=1;continue
            t,a,p,s,n=x;groups[t].append((k,norm(r['question']),a,p,s,n))
        pairs=[]; matching=Counter()
        for t,rows in groups.items():
            for a,b in combinations(rows,2):
                if a[1]==b[1] or a[2]==b[2] or a[3]==b[3] or a[4]==b[4]:continue
                matching[t]+=1
                if matching[t]==1:pairs.append((a[0],b[0],a[3],b[3]))
        assert sum(bad.values())+sum(map(len,groups.values()))==len(data)
        out[split]=dict(rows=len(data),unique_tables=len(all_tables),tables_with_multiple_rows=sum(x>1 for x in all_tables.values()),
                        verified_questions=sum(map(len,groups.values())),qualified_pair_groups=len(pairs),strict_pairs=sum(matching.values()),
                        rejected=bad,one_pair_per_table_seal=sha256(json.dumps(pairs,sort_keys=True).encode()).hexdigest())
    return dict(source_commit=SOURCE,source_sha256=SHA,counts=out,minimum_train_tables=MIN_TRAIN,minimum_dev_tables=MIN_DEV,
                fit_eligible=out['train']['qualified_pair_groups']>=MIN_TRAIN and out['dev']['qualified_pair_groups']>=MIN_DEV,
                scope='Exact table/question disjoint DEV, exact rational arithmetic and unique cell provenance. No model, no outside semantic review or raw text output.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True,choices=(1,));a=p.parse_args();atomic(a.out,census(a.source))
