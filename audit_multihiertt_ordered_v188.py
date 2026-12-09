"""Screen a new corpus for frozen ordered-cell transfer without evidence leakage."""
import argparse
from collections import Counter
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re

from audit_tabmwp_goal_scope_v182 import number,norm
from tabmwp_subtraction_v184 import load
from experiment_queue import atomic

SRC_SHA='0100d9d6832901d0c8ffa3141e548e51c98ecf3ac144407f90d8182ab3bcb0a7'
SRC_COMMIT='f18473da528dede3d9ce2274366d9ee8102ea0fd'
RX=re.compile(r'subtract\(\s*([0-9]+)\s*,\s*([0-9]+)\s*\)')
MIN=32
class Grid(HTMLParser):
    def __init__(self):
        super().__init__();self.rows=[];self.span=False;self.cell=None
    def handle_starttag(self,t,attrs):
        if t=='tr':self.rows.append([])
        if t in ('td','th'):
            self.cell=[]
            if any(k in ('rowspan','colspan') and str(v)!='1' for k,v in attrs):self.span=True
    def handle_endtag(self,t):
        if t in ('td','th') and self.cell is not None:
            if not self.rows:raise ValueError('no table row')
            self.rows[-1].append(norm(''.join(self.cell)));self.cell=None
    def handle_data(self,data):
        if self.cell is not None:self.cell.append(data)

def check(r, train_questions):
    q=r['qa'];m=RX.fullmatch(str(q['program']).strip())
    if not m:return 'not_exact_integer_subtraction',None
    x,y=map(int,m.groups())
    if x==y or max(x,y)>20000 or number(str(q['answer']))!=x-y:return 'unsupported_or_incorrect_answer',None
    if norm(q['question']) in train_questions:return 'exact_train_question_overlap',None
    if q['text_evidence']:return 'annotated_text_evidence',None
    ev=q['table_evidence']
    if len(ev)!=2 or any(not re.fullmatch(r'\d+-\d+-\d+',str(s)) for s in ev):
        return 'not_two_physical_evidence_cells',None
    grids=[];nums=[]
    for t,html in enumerate(r['tables']):
        g=Grid()
        try:g.feed(html);g.close()
        except (TypeError,ValueError):return 'malformed_table',None
        grids.append(g.rows)
        # Do not infer logical coordinates through merged cells.
        if g.span:return 'merged_grid',None
        for i,row in enumerate(g.rows):
            for j,s in enumerate(row):
                v=number(s)
                if v is None:continue
                if v.denominator!=1 or not 0<=v<=20000:return 'nonportable_table_number',None
                nums.append((f'{t}-{i}-{j}',int(v)))
    a=[e for e,v in nums if v==x];b=[e for e,v in nums if v==y]
    if len(a)!=1 or len(b)!=1 or {a[0],b[0]}!=set(ev):return 'nonunique_or_disagrees_with_author_cells',None
    if not 3<=len(nums)<=30:return 'outside_model_candidate_capacity',None
    key=sha256(json.dumps(grids,sort_keys=True).encode()).hexdigest()
    return None,(key,r['uid'],a[0],b[0])

def main(a):
    raw=a.source.read_bytes()
    if sha256(raw).hexdigest()!=SRC_SHA:raise ValueError('source digest')
    rows=json.loads(raw)
    if len(rows)!=1044:raise ValueError('source size')
    fit,_=load(a.training_source,False)
    qs={norm(r['question']) for r in fit}
    rejected=Counter();accepted={}
    for r in rows:
        why,pair=check(r,qs)
        if pair is None:rejected[why]+=1;continue
        k=pair[0]
        if k in accepted:rejected['same_document_tables']+=1;continue
        accepted[k]=pair[1:]
    assert len(accepted)+sum(rejected.values())==len(rows)
    atomic(a.out,dict(rows=len(rows),eligible=len(accepted),minimum=MIN,admit=len(accepted)>=MIN,
                      reasons=rejected,seal=sha256(json.dumps(accepted,sort_keys=True).encode()).hexdigest(),
                      source_commit=SRC_COMMIT,source_sha256=SRC_SHA,
                      scope='Independent source relative to TabMWP training. Aggregate data check only; all tables are visible, gold cells used only for provenance verification.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--training-source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())
