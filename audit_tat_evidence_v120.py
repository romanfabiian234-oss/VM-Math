"""Pinned TAT-QA arithmetic/provenance audit; writes no rows, guesses or model scores."""
from argparse import ArgumentParser
import ast
from collections import defaultdict,Counter
from fractions import Fraction
from hashlib import sha256
import json
from operator import add,mul,sub,truediv
from pathlib import Path
import re
from time import process_time

from experiment_queue import atomic

PIN={"train":"2df6e722cdbaaa37efcbfb280f5c9a15be29a6ec18f618ef936fe63cc6d07c69",
     "dev":"8da095a819af6db3c14877c6df2d4d29960e41d1a63dd1fa853507bd2a616af5"}
NUM=r'(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
CELL=re.compile(rf'\s*([+-]?{NUM})%?\s*')
TEXT=re.compile(rf'(?<![\w.,])[+-]?{NUM}(?![\w]|[.,]\d)')
GROUP=re.compile(r'(?<=\d),(?=\d)')
OPS={ast.Add:add,ast.Sub:sub,ast.Mult:mul,ast.Div:truediv}

def canon(t):
    return ' '.join(t.casefold().split())

def tag(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def replay(source):
    if len(source)>180 or not re.fullmatch(r'[0-9\s.,+*/()\[\]-]+',source):
        raise ValueError('unsafe_grammar')
    s=GROUP.sub('',source).replace('[','(').replace(']',')').strip()
    tree=ast.parse(s,mode='eval').body
    refs=[];ops=[]
    def walk(node,depth=0):
        if depth>5:raise ValueError('too_deep')
        if isinstance(node,ast.BinOp) and type(node.op) in OPS:
            ops.append(type(node.op).__name__)
            left=walk(node.left,depth+1);right=walk(node.right,depth+1)
            return OPS[type(node.op)](left,right)
        if isinstance(node,ast.Constant) or (isinstance(node,ast.UnaryOp) and isinstance(node.op,ast.USub)
                                            and isinstance(node.operand,ast.Constant)):
            lit=ast.get_source_segment(s,node)
            if not lit or not re.fullmatch(r'-?\d{1,10}(?:\.\d{1,7})?',lit):
                raise ValueError('bad_numeric_literal')
            val=Fraction(lit);refs.append(val);return val
        raise ValueError('expression_outside_grammar')
    result=walk(tree)
    if not 1<=len(ops)<=4 or len(set(refs))<2:
        raise ValueError('not_distinct_roles_1_to_4_ops')
    return result,refs,ops

def table_tag(r):
    return tag([[canon(c) for c in row] for row in r['table']['table']])

def evidence(r):
    out=defaultdict(set)
    for row, cells in enumerate(r['table']['table']):
        for col, v in enumerate(cells):
            if m:=CELL.fullmatch(v):
                out[Fraction(m[1].replace(',',''))].add(('table',row,col))
    for p in r['paragraphs']:
        for m in TEXT.finditer(p['text']):
            try: v=Fraction(m[0].replace(',',''))
            except ValueError:continue
            out[v].add(('text',str(p['order']),m.start()))
    return out

def assess(q,features):
    value,refs,ops=replay(q['derivation'])
    answer=Fraction(str(q['answer']))
    scaled=q['scale']=='percent' and abs(value*100-answer)<=Fraction(1,200)
    if not scaled and abs(value-answer)>Fraction(1,200):
        raise ValueError('answer_replay_mismatch')
    mode=q['answer_from']; roles=[]
    # Require unique physical binding across the declared source scope, not the gold paragraphs.
    for v in refs:
        locations=sorted(x for x in features[v] if mode=='table-text' or x[0]==mode)
        if not locations:raise ValueError('implicit_or_missing_operand')
        if len(locations)!=1:raise ValueError('ambiguous_operand')
        roles.append(locations[0])
    used={x[0] for x in roles}
    if mode=='table-text' and used!={'table','text'}:
        raise ValueError('not_actually_hybrid')
    if any(x[0]=='text' and x[1] not in {str(y) for y in q['rel_paragraphs']} for x in roles):
        raise ValueError('text_outside_annotated_support')
    return mode,len(ops)

def run(a):
    t=process_time();rows={}
    for split,digest in PIN.items():
        raw=(a.data/f'{split}.json').read_bytes()
        if sha256(raw).hexdigest()!=digest:raise ValueError('source changed')
        rows[split]=json.loads(raw,parse_float=str)
    train_tables={table_tag(r) for r in rows['train']}
    train_ids={r['table']['uid'] for r in rows['train']}
    train_q={canon(q['question']) for r in rows['train'] for q in r['questions']}
    result={}
    for split,bundles in rows.items():
        counts=Counter();groups=set();seen=set()
        for r in bundles:
            key=table_tag(r); blocked=split=='dev' and (key in train_tables or r['table']['uid'] in train_ids)
            f=evidence(r)
            for q in r['questions']:
                counts['all']+=1
                if q['answer_type']!='arithmetic':continue
                counts['arithmetic']+=1
                if blocked or (split=='dev' and canon(q['question']) in train_q):
                    counts['train_overlap']+=1;continue
                tag_q=(key,canon(q['question']))
                if tag_q in seen:
                    counts['within_split_duplicate']+=1;continue
                seen.add(tag_q)
                try:mode,n=assess(q,f)
                except (ValueError,TypeError,SyntaxError,ZeroDivisionError) as ex:
                    err=str(ex) if type(ex) is ValueError and re.fullmatch(r'[a-z_0-9]+',str(ex)) else type(ex).__name__
                    counts['reject_'+err]+=1;continue
                counts['eligible']+=1
                counts[f'eligible_{mode}_{n}op']+=1
                groups.add(key)
        result[split]=dict(contexts=len(bundles),eligible_contexts=len(groups),counts=counts)
    mh=lambda split: sum(v for k,v in result[split]['counts'].items()
                         if k.startswith('eligible_table-text_') and not k.endswith('1op'))
    atomic(a.out,dict(source_sha256=PIN,results=result,hybrid_multistep_train=mh('train'),
                      hybrid_multistep_dev=mh('dev'),new_review_worthwhile=(mh('train')>=60 and mh('dev')>=20),
                      scope='exact formula and unique visible numeric literals, not reviewed semantics or fit',
                      cpu_seconds=process_time()-t))

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',choices=(1,),type=int,required=True);run(p.parse_args())
