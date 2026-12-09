"""Geometry plus explicit author affine equations; parser interprets only a small AST."""
import argparse, ast, re
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path
from audit_formalgeo_connected_v273 import attempt, check as check_old, equation, input_key, points, value, KINDS, NUM
from audit_formalgeo_proof_source_v266 import records,source,PIN
from experiment_queue import atomic

LETTERS='xyzuvw'
def combine(a,b,sign):
    c=Counter(a)
    for k,v in b.items():
        c[k]+=sign*v
        if not c[k]:del c[k]
    return dict(c)
def affine(raw):
    if len(raw)>90 or not re.fullmatch('[0-9xyzuvw+*/().-]+',raw):raise ValueError('syntax')
    tree=ast.parse(raw,mode='eval')
    if sum(1 for _ in ast.walk(tree))>34:raise ValueError('complex')
    def rec(a):
        if isinstance(a,ast.Constant) and type(a.value) in (int,float):
            lex=ast.get_source_segment(raw,a)
            if not lex or not NUM.fullmatch(lex):raise ValueError('number')
            return {'':Q(lex)}
        if isinstance(a,ast.Name) and len(a.id)==1 and a.id in LETTERS:return {'$'+a.id:Q(1)}
        if isinstance(a,ast.UnaryOp) and isinstance(a.op,(ast.UAdd,ast.USub)):
            return {k:(1 if isinstance(a.op,ast.UAdd) else -1)*v for k,v in rec(a.operand).items()}
        if not isinstance(a,ast.BinOp):raise ValueError('operator')
        x,y=rec(a.left),rec(a.right)
        if isinstance(a.op,(ast.Add,ast.Sub)):return combine(x,y,1 if isinstance(a.op,ast.Add) else -1)
        if isinstance(a.op,ast.Mult):
            if set(y)-{''}:
                x,y=y,x
            if set(y)-{''}:raise ValueError('nonlinear')
            return {k:v*y.get('',0) for k,v in x.items()}
        if isinstance(a.op,ast.Div):
            if set(y)-{''} or not y.get(''):raise ValueError('denominator')
            return {k:v/y[''] for k,v in x.items()}
        raise ValueError('operator')
    return rec(tree.body)
def solve(r,mode,*,strict=False):
    kind,n=KINDS[mode]
    term=kind+r'\(([A-Z]{'+str(n)+r'})\)'
    variable=re.fullmatch(r'Value\((['+LETTERS+r'])\)',r['goal_cdl'].replace(' ',''))
    if not variable:return 'other target',None,()
    target='$'+variable[1]
    facts=set(sum((r[k] for k in ('text_cdl','image_cdl','construction_cdl')),[]))
    def parse(k,nn):
        tag=k+r'\(([A-Z]{'+str(nn)+r'})\)'
        for x in sorted(facts):
            m=re.fullmatch(r'Equal\('+tag+r',(.+)\)',x.replace(' ',''))
            if not m or not points(m[1],nn):continue
            try:a=affine(m[2])
            except (ValueError,SyntaxError,ArithmeticError):continue
            yield m[1],a
    # No partially interpreted mixed-unit target or parser-dependent nonlinear antecedents.
    other,nn=next((k,l) for q,(k,l) in KINDS.items() if q!=mode)
    if any(target in a for _,a in parse(other,nn)):return 'mixed unit target',None,()
    extras=[]
    for lhs,a in parse(kind,n):
        if not any(k and v for k,v in a.items()):continue
        terms=[(lhs,1)]+[(k,-v) for k,v in a.items() if k and v]
        extras.append(equation(terms,a.get('',0),'given'))
    if not any(target in dict(coeff) for coeff,_,_ in extras):return 'no affine binding',None,()
    return attempt(r,mode,extra=extras,variable_goal=target,explicit_shapes=True,strict=strict)

def research(path,mode):
    all_ids=defaultdict(set); cert=defaultdict(set); counts=defaultdict(Counter); templates=defaultdict(Counter)
    for r in records(path):
        s=source(r)
        if s not in ('GeoQA','GeoQA-angle','ge3-train','ge3-validation'):continue
        k=input_key(r);all_ids[s].add(k)
        status,answer,proof=solve(r,mode); counts[s][status]+=1
        if status!='connected certificate':continue
        g=str(r['problem_answer']).strip()
        if not NUM.fullmatch(g):counts[s]['nonrational key']+=1;continue
        if Q(g)!=answer:counts[s]['wrong exact key']+=1;continue
        counts[s]['correct exact key']+=1;cert[s].add(k)
        templates[s][' + '.join(proof)]+=1
    held=cert['ge3-validation']-(all_ids['ge3-train']|all_ids['GeoQA']|all_ids['GeoQA-angle'])
    n=len(cert['GeoQA']);h=len(held)
    return dict(counts={s:dict(c) for s,c in counts.items()},templates={s:dict(c) for s,c in templates.items()},
        fit_roots=n,held_roots=h,fit_admitted=False,raw_volume_only=n>=40 and h>=25,
        held_seal=sha256(repr(sorted(held)).encode()).hexdigest(),mode=mode,
        input_sha256=PIN[path.name],scope='given affine measure bindings and geometry; no author theorem steps, answers or raw pictures used to solve')
def check():
    check_old()
    assert affine('-(2*x-3/2)/4+3*y')=={'$x':Q(-1,2),'':Q(3,8),'$y':Q(3)}
    for bad in ('x*y','x**2','2/x','f(x)','x_y'):
        try:affine(bad)
        except (ValueError,SyntaxError):pass
        else:raise AssertionError(bad)
    r=dict(construction_cdl=['Shape(AB,BC,CA)','Collinear(ABD)'],image_cdl=[],
        text_cdl=['Equal(MeasureOfAngle(BAC),30)','Equal(MeasureOfAngle(ACB),50)',
                  'Equal(MeasureOfAngle(CBD),2*x+10)'],goal_cdl='Value(x)')
    assert solve(r,'angle')==('connected certificate',Q(35),('linear-pair','polygon-angle-sum'))
    assert solve(dict(r,text_cdl=r['text_cdl']+['Equal(LengthOfLine(AB),x)']),'angle')[0]=='mixed unit target'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=tuple(KINDS),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,research(a.source,a.mode))
