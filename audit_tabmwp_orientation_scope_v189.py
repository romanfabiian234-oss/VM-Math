"""Training-only audit: can literal comparative phrases constrain subtraction direction?"""
import argparse
from collections import Counter
from pathlib import Path
import re
from experiment_queue import atomic
from tabmwp_subtraction_v184 import load
from audit_tabmwp_goal_scope_v182 import norm

CUE=re.compile(r'\bhow (?:many|much) (more|fewer|less)\b')
SPLIT=re.compile(r'\bthan\b')
GATE=60
def locate(text,label):
    if len(label)<2 or not re.search(r'[a-z]',label):return []
    return list(re.finditer(r'(?<!\w)'+re.escape(label)+r'(?!\w)',text))
def eligible(q,c1,c2):
    q=norm(q);m=CUE.search(q)
    if not m:return 'no_explicit_comparative',None
    spans=list(SPLIT.finditer(q))
    if len(spans)!=1 or spans[0].start()<=m.end():return 'ambiguous_than',None
    l,r=q[m.end():spans[0].start()],q[spans[0].end():]
    # Require one shared literal dimension: single row compared across columns or vice versa.
    if c1[0]==c2[0] and c1[1]!=c2[1]:
        a,b=c1[4],c2[4]
    elif c1[1]==c2[1] and c1[0]!=c2[0]:
        a,b=c1[3],c2[3]
    else:return 'not_one_shared_axis',None
    if a==b:return 'equal_labels',None
    aa,ab,ba,bb=map(len,(locate(l,a),locate(l,b),locate(r,a),locate(r,b)))
    if (aa,ab,ba,bb)==(1,0,0,1): first_is_gold=True
    elif (aa,ab,ba,bb)==(0,1,1,0): first_is_gold=False
    else:return 'labels_not_unique_on_opposite_sides',None
    return None,(m[1],first_is_gold==(m[1]=='more'), first_is_gold)

def main(a):
    tr,scope=load(a.source,False);out=Counter();by=Counter()
    for x in tr:
        u,v=[x['cells'][i] for i in x['ij']]
        err,res=eligible(x['question'],u,v)
        if err:out[err]+=1;continue
        cue,correct,first=res
        out['qualified']+=1
        out['direction_exact']+=correct
        out['first_label_is_minuend']+=first
        by[cue]+=1
    assert len(tr)==sum(n for k,n in out.items() if k not in ('direction_exact','first_label_is_minuend'))
    atomic(a.out,dict(rows=len(tr),counts=out,cue_counts=by,scope_seal=scope['seal'],
                      admission=(out['qualified']>=GATE and by['more']>=15 and by['fewer']+by['less']>=15),
                      scope='Train only, gold unordered operands supplied only for this diagnostic. Text grammar coverage, not ordinary end-to-end accuracy.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);main(p.parse_args())
