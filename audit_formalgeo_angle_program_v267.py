"""Exact triangle-angle remainder check using narrow local arithmetic and annotated facts."""
import argparse,re
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from audit_formalgeo_proof_source_v266 import records,source
from experiment_queue import atomic
RULE=re.compile(r'triangle_property_angle_sum\(1,([A-Z]{3})\)')
F=re.compile(r'Equal\(MeasureOfAngle\(([A-Z]{3})\),([+-]?\d+(?:\.\d+)?)\)')
GOAL=re.compile(r'Value\(MeasureOfAngle\(([A-Z]{3})\)\)')
NUM=re.compile(r'[+-]?\d+(?:\.\d+)?')
def key(name):
    return min(name,name[::-1])
def tri(c):
    return {key(c),key(c[1:]+c[0]),key(c[2]+c[:2])}
def certificate(r):
    g=GOAL.fullmatch(r['goal_cdl'])
    a=r['problem_answer']
    if not g or not isinstance(a,str) or not NUM.fullmatch(a.strip()):raise ValueError('goal')
    goal=key(g[1]); gold=Fraction(a.strip())
    givens={}
    for tag,exprs in [('text',r['text_cdl']),('diagram',r['image_cdl'])]:
        for x in exprs:
            if m:=F.fullmatch(x.replace(' ','')):
                k=key(m[1]);v=Fraction(m[2])
                if not 0<v<180:continue
                givens.setdefault(k,{}).setdefault(v,set()).add(tag)
    if goal in givens:raise ValueError('target already given')
    implied=set(); template=[]
    for t in r['theorem_seqs']:
        if not (m:=RULE.fullmatch(t)) or len(set(m[1]))!=3:continue
        angles=tri(m[1])
        if goal not in angles:continue
        rest=sorted(angles-{goal})
        if any(len(givens.get(x,()))!=1 for x in rest):continue
        values=[next(iter(givens[x])) for x in rest]
        num=180-sum(values,Fraction(0))
        if not 0<num<180:continue
        implied.add(num)
        template.append((m[1],tuple(values),all('text' in givens[x][v] for x,v in zip(rest,values))))
    if len(implied)!=1:raise ValueError('insufficient or conflict')
    return gold==next(iter(implied)),any(x[2] for x in template),tuple(template)
def audit(root):
    ct={}; seals={};examples={}
    for r in records(root/'formalgeo7k_v1.tar.gz'):
        s=source(r)
        if s is None:continue
        c=ct.setdefault(s,Counter());c['rows']+=1
        try:eq,txt,p=certificate(r)
        except (ValueError,ZeroDivisionError):continue
        c['triangle_angle_remainder_attemptable']+=1
        if not eq:
            c['author_numeric_key_not_exact']+=1;continue
        c['traced_givens_and_exact_answer']+=1
        c['entirely_text_anchored']+=int(txt)
        # Pair of unordered numeric operands guards exact arithmetic-template overlap.
        values=tuple(sorted(str(x) for x in p[0][1]))
        seals.setdefault(s,[]).append((r['problem_id'],values))
        examples.setdefault(s,set()).add(values)
    cross=len(examples.get('GeoQA',set())&examples.get('ge3-validation',set()))
    return dict(sources={s:dict(c) for s,c in ct.items()},distinct_operands={s:len(k) for s,k in examples.items()},
      exact_operand_overlap_geoqa_vs_ge3_valid=cross,seals={s:sha256(repr(sorted(x)).encode()).hexdigest() for s,x in seals.items()},
      fit_admitted=False,scope='conditional on author-annotated matching theorem, not raw solver or visual score')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    assert certificate(dict(goal_cdl='Value(MeasureOfAngle(ABC))',problem_answer='85',text_cdl=['Equal(MeasureOfAngle(BCA),40)','Equal(MeasureOfAngle(CAB),55)'],image_cdl=[],theorem_seqs=['triangle_property_angle_sum(1,ABC)']))[:2]==(True,True)
    atomic(a.out,audit(a.source))
