"""Fingerprint-separated FinQA transfer of frozen TAT-QA models."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
import gzip,hashlib,json,re
from pathlib import Path
from time import process_time

from audit_tat_evidence_v120 import PIN,table_tag,canon,replay,evidence
from screen_finqa_text_roles import HASH
from experiment_queue import atomic
import train_tat_plan_v124 as v
import torch
from train_tat_multiset_v128 import Joint
from train_tat_capacity_v129 import Widened

PAT=re.compile(r'(add|subtract|multiply|divide)\(\s*([^,()]+),\s*([^,()]+)\s*\)')
OP=dict(add='+',subtract='-',multiply='*',divide='/')
LIT=re.compile(r'-?\d+(?:\.\d+)?')
def parse(s):
    chunks=list(PAT.finditer(s))
    if len(chunks)!=2 or re.sub(r'\s','',','.join(x[0] for x in chunks))!=re.sub(r'\s','',s):
        raise ValueError('not_literal_two_step')
    op,a,b=chunks[0].groups(); args=[a.strip(),b.strip()]
    if not all(LIT.fullmatch(x) for x in args):raise ValueError('not_literal_two_step')
    temp='('+args[0]+OP[op]+args[1]+')'
    op,p,q=chunks[1].groups();p=p.strip();q=q.strip()
    if p=='#0' and LIT.fullmatch(q):return temp+OP[op]+q
    if q=='#0' and LIT.fullmatch(p):return p+OP[op]+temp
    raise ValueError('not_single_arithmetic_chain')

def tablesig(tab):
    x={'table':{'table':tab},'paragraphs':[]}
    cells=evidence(x)
    return tuple(sorted((q,len(pos)) for q,pos in cells.items()))

def prepare(a):
    raw=gzip.open(a.finqa,'rb').read(); tr=a.tat.read_bytes()
    digest=lambda z:hashlib.sha256(z).hexdigest()
    if digest(raw)!=HASH['test'] or digest(tr)!=PIN['train']:raise ValueError('input file changed')
    source=json.loads(raw,parse_float=str); tat=json.loads(tr,parse_float=str)
    tables={table_tag(r) for r in tat}
    signatures={tablesig(r['table']['table']) for r in tat}
    questions={canon(q['question']) for r in tat for q in r['questions']}
    admitted=[]; c=Counter(); seen=set()
    for r in source:
        f=r['qa']; tab=r['table']
        rr={'table':{'table':tab,'uid':r['id']},'paragraphs':[],'questions':[]}
        key=table_tag(rr);q=canon(f['question'])
        if not f['gold_inds'] or not all(i.startswith('table_') for i in f['gold_inds']):
            c['not_official_table_only']+=1;continue
        if key in tables or tablesig(tab) in signatures or q in questions or (key,q) in seen:
            c['exact_overlap_or_duplicate']+=1;continue
        seen.add((key,q))
        try:
            x=parse(f['program'])
            ans=Fraction(str(f['exe_ans']).replace(',',''))
            z,_,_=replay(x)
            if abs(z-ans)>Fraction(1,200):raise ValueError('answer_scale_not_direct')
        except (ValueError,ZeroDivisionError,SyntaxError,TypeError):
            c['not_verified_direct_two_step']+=1;continue
        rr['questions'].append(dict(derivation=x,question=f['question'],answer=str(ans),
                      answer_type='arithmetic',answer_from='table',rel_paragraphs=[],scale=''))
        admitted.append(rr)
    test=v.pack(admitted)
    return test,dict(source_rows=len(source),adapter_candidates=len(admitted),rejections=c,
        full_eligible=len(test),table_groups=len({r[-1] for r in test}),source_hashes=[HASH['test'],PIN['train']],
        qualifying=len(test)>=25 and len({r[-1] for r in test})>=20,
        scope='table-only direct-scale FinQA TEST, exact table/content/value signature/question overlap exclusions; filing overlap unknown')

def run(a):
    t=process_time();torch.set_num_threads(a.threads)
    test,r=prepare(a)
    if a.mode=='frozen':
        if not r['qualifying']: raise ValueError('cohort did not reach gate')
        results={}
        for arm,cls in [('joint',Joint),('widened',Widened)]:
            for s in (37,83):
                p=a.state/f'v129-capacity-{arm}-{s}'
                w=p/'weights.pt'
                stamp=json.loads((p/'result.json').read_text())
                if hashlib.sha256(w.read_bytes()).hexdigest()!=stamp['weights_sha256']:
                    raise ValueError('weights digest changed')
                net=cls().eval();net.load_state_dict(torch.load(w,weights_only=True))
                with torch.inference_mode():results[f'{arm}-{s}']=v.scored(net,test)
        r['results']=results
    # A numeric field lets the existing frontier read only declared structured evidence.
    r['pass_data']=int(r['qualifying'])
    atomic(a.out,dict(r,mode=a.mode,cpu_seconds=process_time()-t))

if __name__=='__main__':
    p=ArgumentParser()
    for k in ('out','finqa','tat','state'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--mode',choices=('scope','frozen'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);run(p.parse_args())
