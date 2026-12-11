"""Preserve original expression-domain premises before any symbolic simplification."""
import argparse,ast
from pathlib import Path
from random import Random
from collections import Counter
from sympy import Symbol,Integer,Rational,simplify,diff,exp,log,sqrt,sin,cos,tan,Abs
from experiment_queue import atomic

X={k:Symbol(k,real=True) for k in ('x','y')}
F={'exp':exp,'log':log,'sqrt':sqrt,'sin':sin,'cos':cos,'tan':tan,'abs':Abs}
class Unsupported(ValueError):pass
def scalar(node):
    if isinstance(node,ast.Constant) and type(node.value) is int:
        if abs(node.value)>1000000:raise Unsupported()
        return Integer(node.value)
    if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
        return scalar(node.operand)*(-1 if isinstance(node.op,ast.USub) else 1)
    if isinstance(node,ast.BinOp) and isinstance(node.op,ast.Div):
        a,b=scalar(node.left),scalar(node.right)
        if b==0:raise Unsupported()
        return a/b
    raise Unsupported()
def parse(src):
    if len(src)>500:raise Unsupported()
    tree=ast.parse(src,mode='eval').body
    def walk(n,G):
        if isinstance(n,ast.Name) and n.id in X:return X[n.id]
        if isinstance(n,ast.Constant):return scalar(n)
        if isinstance(n,ast.UnaryOp) and isinstance(n.op,(ast.UAdd,ast.USub)):
            return walk(n.operand,G)*(-1 if isinstance(n.op,ast.USub) else 1)
        if isinstance(n,ast.BinOp):
            a=walk(n.left,G)
            if isinstance(n.op,ast.Pow):
                b=scalar(n.right)
                if abs(b)>12 or b.q>12:raise Unsupported()
                if b.q!=1:
                    # Principal fractional powers need positive bases in the
                    # derivative routine, and no odd-denominator negative
                    # branches are silently substituted.
                    if b.q%2!=0:raise Unsupported()
                    G.append(('positive' if b<0 else 'nonnegative_boundary',a))
                elif b<0:G.append(('nonzero',a))
                return a**b
            b=walk(n.right,G)
            if isinstance(n.op,ast.Add):return a+b
            if isinstance(n.op,ast.Sub):return a-b
            if isinstance(n.op,ast.Mult):return a*b
            if isinstance(n.op,ast.Div):G.append(('nonzero',b));return a/b
            raise Unsupported()
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in F and len(n.args)==1 and not n.keywords:
            a=walk(n.args[0],G);k=n.func.id
            if k=='log':G.append(('positive',a))
            if k=='sqrt':G.append(('nonnegative_boundary',a))
            if k=='tan':G.append(('nonzero',cos(a)))
            if k=='abs':G.append(('abs_kink',a))
            return F[k](a)
        raise Unsupported()
    G=[];R=walk(tree,G);return R,G
def certified(src,coords):
    try:R,G=parse(src)
    except (Unsupported,SyntaxError):return 'unsupported',None
    at=dict(zip(X.values(),coords));bnd=False
    for k,v in G:
        w=simplify(v.subs(at))
        if k=='nonzero':
            if w.is_zero:return 'undefined',None
            if w.is_zero is not False:return 'unknown',None
        if k=='positive':
            if w.is_positive is False:return 'undefined',None
            if w.is_positive is not True:return 'unknown',None
        if k=='nonnegative_boundary':
            if w.is_negative:return 'undefined',None
            if w.is_zero:bnd=True
            elif w.is_positive is not True:return 'unknown',None
        if k=='abs_kink':
            if w.is_zero:bnd=True
            elif w.is_zero is not False:return 'unknown',None
    z=simplify(R.subs(at))
    if z.is_zero is False:return 'off_curve',None
    if z.is_zero is not True:return 'unknown',None
    if bnd:return 'no_regular_neighborhood_certified',None
    E=[simplify(diff(R,v).subs(at)) for v in X.values()]
    if all(v.is_zero for v in E):return 'singular',None
    if E[1].is_zero and E[0].is_zero is False:return 'vertical',None
    if E[1].is_zero is False:return 'finite',simplify(-E[0]/E[1])
    return 'unknown',None
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    controls=Counter();g=Random(599)
    for i in range(180):
        v=g.randint(-12,12);p=g.randint(1,8);u=g.randint(-9,9)
        for src in (f'(x-({v}))/(x-({v})) -1 + y-({u})',f'0*log(x-({v}))+ y-({u})',f'y-({u})+0/(x-({v}))'):
            R,G=parse(src)
            assert simplify(R.subs(dict(zip(X.values(),[v,u]))))==0
            assert certified(src,[v,u])[0]=='undefined'
            assert certified(src,[v+p,u])[0]=='finite'
            controls['silently_cancelled_invalid_points']+=1
        assert certified(f'sqrt(x-({v}))+y-({u})',[v,u])[0]=='no_regular_neighborhood_certified'
        assert certified(f'x*x+y*y-({p*p})',[p,0])[0]=='vertical'
        controls['topological_boundary_cases']+=2
    for token in ('cos(x, y)','a+x','x*y**y','sin(x, keyword=1)','x**(1/3)'):
        assert certified(token,[0,0])[0]=='unsupported'
    atomic(a.out,dict(route='preserved_original_domain_precheck',checks=controls,
       proof='A closed arithmetic AST walks the unsimplified source to collect denominator, log, tan, radical, and other guards before simplifying the residual. Original domain, curve membership, and regular open neighborhood are checked before tangent geometry. After regularity, finite and vertical derivative targets are separate. Unsupported real-power conventions and unknown signs fail closed; not a universal expression parser.'))
if __name__=='__main__':main()
