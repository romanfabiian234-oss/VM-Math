"""Extract a narrow exact two-operation class from one marked expression.
No arbitrary evaluation: the parser accepts only three ASCII decimal leaves,
two binary operators and balanced arithmetic parentheses. Three visible
slots must each be used once and match distinct integer literals exactly.
"""
from collections import Counter
from pathlib import Path
import ast,hashlib,re,json,argparse
import d12xar_chart_check_v2 as P
S=P.R.S;E=S.E
OPS={ast.Add:0,ast.Sub:1,ast.Mult:2,ast.Div:3}
def evaluate(s,x):
    if len(x)!=3 or len(set(x))!=3 or any(type(i)!=int or not 0<=i<=999999 for i in x):return
    if len(s)>100 or not re.fullmatch(r'[0-9()+*/ \-]+',s)or '**'in s or '//'in s:return
    if len(re.findall(r'[0-9]+',s))!=3:return
    try:root=ast.parse(s.strip(),mode='eval').body
    except (SyntaxError,ValueError):return
    def leaf(t):
        if type(t) is ast.Constant and type(t.value)is int and t.value in x:
            return x.index(t.value)
    def op(t):return type(t)is ast.BinOp and type(t.op)in OPS
    if not op(root):return
    a,b=root.left,root.right
    if op(a)==op(b):return
    if op(a):node=a;z=b;rev=False
    else:node=b;z=a;rev=True
    i,j,k=leaf(node.left),leaf(node.right),leaf(z)
    if None in (i,j,k) or len({i,j,k})!=3:return
    u,v=OPS[type(node.op)],OPS[type(root.op)]
    if u in (0,2) and i>j:i,j=j,i
    p=i,j,k,u,({1:4,3:5}.get(v,v) if rev else v)
    y=S.D.evaluate(p,x)
    assert y==S.D.Q.value(p,x)
    if y is None:return
    return p,y
def test():
    x=(2,3,6)
    for s,y in [('2+3*6',20),('(2+3)*6',30),('6/(3-2)',6),('6/2/3',1),('3-6/2',0),('6-(3*2)',0)]:
        assert evaluate(s,x)[1]==y
    bad=['(3/2)*6','6/(2-3*1)','6-2+2','2*4+6','+2+3+6','-2+3+6',
        '2**3+6','2/3.0+6','6//3+2','2+3+6,','2+3+6)','2+3+6+0','2+3','2+36','x+3+6']
    assert all(evaluate(s,x)is None for s in bad)
    return dict(positive=6,rejected=len(bad))
def inventory(src):
    W=P.modules();B=W.B;U=W.U;T,A,L=U.read(src)
    old={r[0]for r in T+A}
    checks=Counter();cases={};conflict=set()
    for row in B.raw(src,'train'):
        spans=re.findall(r'<<([^<>]+)>>',row['answer'])
        if len(spans)!=1:continue
        if row['answer'].count('<<')!=1 or row['answer'].count('>>')!=1:continue
        checks['single_display']+=1
        try:t,x=B.parse_extended(row['question'])
        except ValueError:continue
        if len(x)!=3 or len(set(x))!=3:continue
        checks['three_distinct']+=1
        if int(hashlib.sha256(' '.join(t).encode()).hexdigest(),16)%7==0:continue
        checks['after_reserve']+=1
        eq=re.fullmatch(r'([^=]+)=\s*([0-9]+)\s*',spans[0])
        final=re.search(r'####\s*([0-9]+)\s*$',row['answer'])
        if not eq or not final or int(eq[2])!=int(final[1]):continue
        parsed=evaluate(eq[1],x)
        if not parsed:continue
        p,y=parsed
        if y!=int(final[1]):continue
        assert B.runplan(x,p)==y
        checks['grammar_match']+=1
        if t in old:checks['old']+=1;continue
        if t in cases and E.key(cases[t][1])!=E.key(p):conflict.add(t)
        cases.setdefault(t,(t,p,x,y,None))
    X=[r for t,r in cases.items() if t not in conflict]
    checks['conflicting_masks']=len(conflict);checks['new']=len(X)
    f,g,m=U.groups(T,A);ff,gg,mm=U.groups(T,A+X)
    unchanged=f==ff and g==gg[:len(A)]
    return T,A,L,f,g,X,gg[len(A):],checks,unchanged
def run(src):
    checks=test();T,A,L,f,g,X,h,counts,ok=inventory(src)
    return dict(route='single_display_grounded_coverage',source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       checks=checks,filter=counts,cohort=P.R.digest([X,h]),folds=Counter(h),old_unchanged=ok,
       exposed_operation_pairs=Counter(str(r[1][3:])for r in X),limits='Arithmetic screen only. Repeated numeric values excluded; unique constants can still be conceptually distinct. Not language verification or benchmark accuracy.')
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    d=run(a.train)
    with a.out.open('x')as f:json.dump(d,f,indent=2,sort_keys=True)
if __name__=='__main__':main()
