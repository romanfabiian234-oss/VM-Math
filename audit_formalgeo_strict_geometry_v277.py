"""Compare stronger physical/convex checks and map missing rules offline."""
import argparse,re
from collections import Counter,defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from audit_formalgeo_connected_v273 import attempt,input_key,NUM
from audit_formalgeo_affine_binding_v275 import solve,check as check_old
from audit_formalgeo_proof_source_v266 import records,source,PIN
from experiment_queue import atomic
R=re.compile(r'([a-z_]+)\(')
BUILT={'triangle_property_angle_sum','quadrilateral_property_angle_sum','adjacent_complementary_angle',
       'vertical_angle','line_addition','isosceles_triangle_property_angle_equal','parallelogram_property_opposite_line_equal'}
def variants(r,mode):
    goal=r['goal_cdl']
    if 'Value(MeasureOfAngle(' in goal and mode=='angle' or 'Value(LengthOfLine(' in goal and mode=='length':
        return 'named',attempt(r,mode),attempt(r,mode,strict=True)
    if re.fullmatch(r'Value\([xyzuvw]\)',goal):return 'variable',solve(r,mode),solve(r,mode,strict=True)
    return 'other',('other target',None,()),('other target',None,())
def audit(path,task):
    stat=defaultdict(Counter);missing=defaultdict(Counter); seen=defaultdict(set); certified=defaultdict(set)
    for r in records(path):
        s=source(r)
        if s not in ('GeoQA','GeoQA-angle','ge3-train','ge3-validation'):continue
        h=input_key(r);seen[s].add(h)
        for mode in ('angle','length'):
            form,original,checked=variants(r,mode)
            if form=='other':continue
            x,a,_=original;y,b,_=checked
            k=f'{s}/{mode}/{form}'
            if task=='audit':
                stat[k][f'{x} -> {y}']+=1
                if y!='connected certificate':continue
                g=str(r['problem_answer']).strip()
                if not NUM.fullmatch(g):stat[k]['nonrational']+=1;continue
                if Q(g)!=b:stat[k]['wrong exact']+=1;continue
                stat[k]['correct exact']+=1;certified[s].add(h)
                if x=='connected certificate' and a!=b:stat[k]['changed exact value']+=1
            elif y=='underdetermined':
                # Author theorem metadata is used only after unblinded solver failure, never to solve.
                names={m[1] for t in r['theorem_seqs'] if (m:=R.match(t))}
                missing[k].update(names-BUILT)
    held=certified['ge3-validation']-(seen['GeoQA']|seen['GeoQA-angle']|seen['ge3-train'])
    return dict(task=task,scope='strict exact replay comparison or retrospective rule-family inventory only',
        counts={k:dict(v) for k,v in stat.items()}, top_missing_rules={k:v.most_common(12) for k,v in missing.items()},
        successful_fit_roots=len(certified['GeoQA']),successful_held_roots=len(held),
        held_seal=sha256(repr(sorted(held)).encode()).hexdigest(),
        fit_admitted=False,input_sha256=PIN[path.name])
def check():
    check_old()
    r=dict(construction_cdl=['Shape(AB,BC,CA)','Collinear(ABD)'],image_cdl=[],
        text_cdl=['Equal(MeasureOfAngle(BAC),30)','Equal(MeasureOfAngle(ACB),50)',
             'Equal(MeasureOfAngle(CBD),2*x+110)'],goal_cdl='Value(x)')
    assert solve(r,'angle')[0]=='invalid value'
    assert solve(r,'angle',strict=True)[1]==-15
    t=dict(construction_cdl=['Shape(AB,BC,CD,DA)'],image_cdl=[],goal_cdl='Value(MeasureOfAngle(DAB))',
        text_cdl=['Equal(MeasureOfAngle(ABC),90)','Equal(MeasureOfAngle(BCD),90)','Equal(MeasureOfAngle(CDA),90)'])
    assert attempt(t,'angle')[1]==90 and attempt(t,'angle',strict=True)[0]=='underdetermined'
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--task',choices=('audit','deficit'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,audit(a.source,a.task))
