"""Grounded affine angle/length certificates from supplied FormalGeo CDL; no oracle steps."""
import argparse, re
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from pathlib import Path

from audit_formalgeo_proof_source_v266 import records, source, PIN
from experiment_queue import atomic

NUM = re.compile(r'[+-]?\d+(?:\.\d+|/[1-9]\d*)?')
PRED = re.compile(r'([A-Za-z]+)\(([A-Z,]+)\)')
KINDS = {'angle': ('MeasureOfAngle',3), 'length': ('LengthOfLine',2)}
def key(s):
    return min(s,s[::-1])
def points(s,n):
    return len(s)==n and len(set(s))==n and s.isascii() and s.isalpha() and s.isupper()
def cycle(s):
    return list(zip(s,s[1:]+s[:1]))
def shape(args):
    return len(args) in (3,4) and all(points(x,2) for x in args) and all(
        a[-1]==b[0] for a,b in zip(args,args[1:]+args[:1])) and points(''.join(a[0] for a in args),len(args))
def equation(terms,value,tag):
    co=Counter()
    for name,v in terms:co[key(name)]+=v
    coeff=tuple(sorted((k,c) for k,c in co.items() if c))
    return coeff,Q(value),tag

def value(rows,target,*,physical=None):
    """Exact sparse Gauss-Jordan; absent goal/free coefficient => cannot determine."""
    piv={}
    for coeff,b,_ in rows:
        a=dict((k,Q(c)) for k,c in coeff)
        for p,(u,v) in piv.items():
            if p not in a:continue
            c=a[p]; b-=c*v
            for k,d in u.items():
                a[k]=a.get(k,Q(0))-c*d
                if not a[k]:del a[k]
        if not a:
            if b:return 'conflict',None
            continue
        z=min(a); c=a[z]
        u={k:d/c for k,d in a.items()}; b/=c
        for p,(x,y) in list(piv.items()):
            if z not in x:continue
            c=x[z]
            for k,d in u.items():
                x[k]=x.get(k,Q(0))-c*d
                if not x[k]:del x[k]
            piv[p]=(x,y-c*b)
        piv[z]=(u,b)
    if physical is not None:
        if any(not k.startswith('$') and len(u)==1 and (v<=0 or (physical=='angle' and v>=180))
               for k,(u,v) in piv.items()):return 'unphysical component',None
    if target in piv and len(piv[target][0])==1:return 'exact',piv[target][1]
    return 'underdetermined',None

def formulas(r,mode,*,extra=(),variable_goal=None,explicit_shapes=False,strict_polygons=False):
    kind,n=KINDS[mode]; term=kind+r'\(([A-Z]{'+str(n)+r'})\)'
    goal=re.fullmatch(r'Value\('+term+r'\)',r['goal_cdl'].replace(' ',''))
    if not variable_goal and (not goal or not points(goal[1],n)):return
    goal=variable_goal or key(goal[1]); direct=list(extra)
    col=set(); polys=set(); rays=set(); perp=set(); quads=set();iso=set();rightquads=set()
    def seg(p):
        rays.add(key(p))
    for expr in sorted(set(sum((r[k] for k in ('text_cdl','image_cdl','construction_cdl')),[]))):
        expr=expr.replace(' ','')
        g=re.fullmatch(r'Equal\('+term+r',(.+)\)',expr)
        if g and points(g[1],n):
            m=re.fullmatch(term,g[2]); lhs=g[1]
            if NUM.fullmatch(g[2]):
                q=Q(g[2])
                if q>0 and (mode!='angle' or q<180):direct.append(equation([(lhs,1)],q,'given'))
            elif m and points(m[1],n):
                direct.append(equation([(lhs,1),(m[1],-1)],0,'given'))
            for a in [lhs]+([m[1]] if m and points(m[1],n) else []):
                if mode=='angle':seg(a[:2]);seg(a[1:])
                else:seg(a)
        m=PRED.fullmatch(expr)
        if not m:continue
        p,args=m[1],m[2].split(',')
        a=args[0]
        if p=='Shape':
            for s in args:
                if points(s,2):seg(s)
            if shape(args):polys.add(''.join(s[0] for s in args))
        elif p=='Collinear' and len(args)==1 and 3<=len(a)<=12 and points(a,len(a)):
            col.add(min(a,a[::-1]))
        elif p=='Polygon' and len(args)==1 and len(a) in (3,4) and points(a,len(a)):
            polys.add(a)
            for u,v in cycle(a):seg(u+v)
        elif p=='PerpendicularBetweenLine' and len(args)==2 and all(points(x,2) for x in args):
            common=set(a)&set(args[1])
            if len(common)==1:
                b=next(iter(common)); x=next(iter(set(a)-common)); y=next(iter(set(args[1])-common))
                seg(x+b);seg(y+b);perp.add(key(x+b+y))
        elif p in ('Parallelogram','Rectangle','Rhombus','Square') and len(args)==1 and points(a,4):
            quads.add(a)
            if p in ('Rectangle','Square'):rightquads.add(a)
            for u,v in cycle(a):seg(u+v)
        elif p=='IsoscelesTriangle' and len(args)==1 and points(a,3):iso.add(a)
    potential=[*direct]; derived=[]
    if mode=='angle':
        if not variable_goal:seg(goal[:2]);seg(goal[1:])
        opposites=defaultdict(set)
        for a in col:
            for i,b in enumerate(a):
                for x in a[:i]:
                    for y in a[i+1:]:
                        # The asserted order is the premise for opposite rays.
                        seg(x+b);seg(y+b);opposites[b].add(key(x+y))
        if explicit_shapes:
            for a,b,c in sorted(iso):
                derived.append(equation([(a+b+c,1),(b+c+a,-1)],0,'isosceles-base-angle'))
            for a in sorted(rightquads):
                for i,b in enumerate(a):
                    derived.append(equation([(a[i-1]+b+a[(i+1)%4],1)],90,'explicit-rectangle'))
        neigh=defaultdict(set)
        for x,y in rays:neigh[x].add(y);neigh[y].add(x)
        convex={frozenset(a) for a in quads}
        for a in sorted(polys):
            if strict_polygons and len(a)==4 and frozenset(a) not in convex:continue
            derived.append(equation([(a[i-1]+b+a[(i+1)%len(a)],1) for i,b in enumerate(a)],
                                      180 if len(a)==3 else 360,'polygon-angle-sum'))
        for a in sorted(perp):derived.append(equation([(a,1)],90,'perpendicular'))
        for b, pairs in sorted(opposites.items()):
            for x,y in sorted(pairs):
                for z in sorted(neigh[b]-{x,y}):
                    derived.append(equation([(x+b+z,1),(z+b+y,1)],180,'linear-pair'))
                for z,w in sorted(pairs):
                    if (x,y)>=(z,w) or len({x,y,z,w})<4:continue
                    for lhs,rhs in ((x+b+z,y+b+w),(x+b+w,y+b+z)):
                        derived.append(equation([(lhs,1),(rhs,-1)],0,'vertical-angle'))
    else:
        for a in sorted(col):
            for i,x in enumerate(a):
                for j,y in enumerate(a[i+1:],i+1):
                    for z in a[j+1:]:
                        derived.append(equation([(x+z,1),(x+y,-1),(y+z,-1)],0,'ordered-segment-sum'))
        for x,y,z,w in sorted(quads):
            for lhs,rhs in [(x+y,z+w),(y+z,w+x)]:
                derived.append(equation([(lhs,1),(rhs,-1)],0,'opposite-sides'))
    # Restrict computations/contradictions to the target-connected component.
    cls={'given':0}; rows={}
    for a,b,t in sorted(potential+derived,key=lambda x:(cls.get(x[2],1),x)):
        if a:rows.setdefault((a,b),t)
    rem=[(a,b,t) for (a,b),t in rows.items()]; connected=[]; seen={goal}
    while rem:
        rest=[]
        for row in rem:
            names={k for k,_ in row[0]}
            if names&seen:connected.append(row);seen|=names
            else:rest.append(row)
        if len(rest)==len(rem):break
        rem=rest
    return goal,connected

def attempt(r,mode,*,strict=False,**kwargs):
    f=formulas(r,mode,strict_polygons=strict,**kwargs)
    if not f:return 'other target',None,()
    target,rows=f
    if len(rows)>180:return 'bounded skip',None,()
    status, answer=value(rows,target,physical=mode if strict else None)
    if status!='exact':return status,None,()
    if not (strict and target.startswith('$')) and (answer<=0 or (mode=='angle' and answer>=180)):
        return 'invalid value',None,()
    givens=[row for row in rows if row[2]=='given']
    derived=[row for row in rows if row[2]!='given']
    if value(givens,target)==('exact',answer):return 'stated facts only',answer,()
    if any(value(givens+[row],target)==('exact',answer) for row in derived):
        return 'one-rule shortcut',answer,()
    for row in tuple(derived):
        reduced=[x for x in derived if x!=row]
        if value(givens+reduced,target)==('exact',answer):derived=reduced
    assert len(derived)>=2 and all(value(givens+[x for x in derived if x!=row],target)[0]=='underdetermined' for row in derived)
    return 'connected certificate',answer,tuple(sorted(row[2] for row in derived))

def input_key(r):
    return sha256(repr(sorted(set(x.replace(' ','') for k in ('construction_cdl','text_cdl','image_cdl') for x in r[k]))).encode()).hexdigest()

def audit(path,mode):
    all_inputs=defaultdict(set); found=defaultdict(dict); out=defaultdict(Counter); sig=defaultdict(Counter)
    for r in records(path):
        s=source(r)
        if s not in ('GeoQA','GeoQA-angle','ge3-train','ge3-validation'):continue
        out[s]['source rows']+=1
        k=input_key(r); all_inputs[s].add(k)
        status,answer,proof=attempt(r,mode);out[s][status]+=1
        if status!='connected certificate':continue
        gold=str(r['problem_answer']).strip()
        if not NUM.fullmatch(gold):out[s]['nonrational key']+=1;continue
        if Q(gold)!=answer:out[s]['wrong exact key']+=1;continue
        out[s]['correct exact key']+=1
        sig[s][' + '.join(proof)]+=1
        found[s].setdefault(k,proof)
    held=set(found['ge3-validation'])-set.union(*(all_inputs[s] for s in ('GeoQA','GeoQA-angle','ge3-train')))
    return {'mode':mode,'counts':{s:dict(c) for s,c in out.items()},
      'templates':{s:dict(c) for s,c in sig.items()},'verified_fit_roots':len(found['GeoQA']),
      'verified_held_roots_exact_input_dedup':len(held),
      'held_seal':sha256(repr(sorted(held)).encode()).hexdigest(),
      'minimum_volume_only':len(found['GeoQA'])>=40 and len(held)>=25,
      'fit_admitted':False,'input_sha256':PIN[path.name],
      'scope':'author formal facts only; no theorem IDs, proof order, answer, raw language or pixels during proof'}

def check():
    giv=['Equal(MeasureOfAngle(BAC),30)','Equal(MeasureOfAngle(ACB),50)']
    r=dict(construction_cdl=['Shape(AB,BC,CA)','Collinear(ABD)'],
           text_cdl=giv,image_cdl=[],goal_cdl='Value(MeasureOfAngle(CBD))')
    assert attempt(r,'angle')==('connected certificate',Q(80),('linear-pair','polygon-angle-sum'))
    assert attempt(dict(r,construction_cdl=['Shape(AB,CA,BC)','Collinear(ABD)']),'angle')[0]=='underdetermined'
    assert attempt(dict(r,text_cdl=giv+['Equal(MeasureOfAngle(ABC),90)']),'angle')[0]=='conflict'
    assert attempt(dict(r,construction_cdl=['Shape(AB,BC,CA)','Collinear(BAD)']),'angle')[0]=='underdetermined'
    t=dict(construction_cdl=['Collinear(ABCD)'],text_cdl=['Equal(LengthOfLine(AD),19/2)',
        'Equal(LengthOfLine(AB),3)','Equal(LengthOfLine(CD),4)'],image_cdl=[],goal_cdl='Value(LengthOfLine(BC))')
    assert attempt(t,'length')[:2]==('connected certificate',Q(5,2))
    assert attempt(dict(t,text_cdl=t['text_cdl'][:-1]),'length')[0]=='underdetermined'
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--mode',choices=tuple(KINDS),required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,audit(a.source,a.mode))
