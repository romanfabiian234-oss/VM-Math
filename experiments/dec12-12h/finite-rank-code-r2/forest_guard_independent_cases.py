"""Independent preregistered typed guard probes, no model or language inputs."""
from itertools import product
class IntSubclass(int):pass
class ListSubclass(list):pass
class StrSubclass(str):pass

def reference(tree,x,den,profile):
    if type(tree)not in (tuple,list)or len(tree)!=3:raise ValueError('tree')
    for edge in tree:
        if type(edge)not in (tuple,list)or len(edge)!=2:raise ValueError('edge')
        p,s=edge
        if type(p)is not int or p not in range(3)or type(s)is not int or s not in (-1,1):raise ValueError('edge scalar')
    if any(p==i and s!=1 for i,(p,s)in enumerate(tree)):raise ValueError('root')
    if type(x)not in (tuple,list)or len(x)!=3 or any(type(n)is not int for n in x):raise ValueError('x')
    if type(den)is not int or den not in (1,3):raise ValueError('den')
    if type(profile)is not str or profile not in ('signed','counts','positive'):raise ValueError('profile')
    def eval_node(i,path):
        if i in path:raise ValueError('cycle')
        p,s=tree[i]
        return x[i]if p==i else eval_node(p,path+(i,))+s*x[i]
    y=tuple(eval_node(i,())for i in range(3))
    if profile=='counts'and any(n<0 for n in x+y):raise ValueError('count domain')
    if profile=='positive'and any(n<=0 for n in x+y):raise ValueError('positive domain')
    v=sum(y)
    return v//den if v%den==0 else None

def families():
    return list(product(*[[(p,s)for p in range(3)for s in (-1,1)]for i in range(3)]))

def malformed():
    good=((0,1),(0,1),(1,-1));x=(9,3,2)
    wrongtrees=[None,{},'012',(),good[:2],good+(good[0],),ListSubclass(good),((0,-1),(1,1),(2,1)),((3,1),(1,1),(2,1)),((-1,1),(1,1),(2,1)),((True,1),(1,1),(2,1)),((IntSubclass(0),1),(1,1),(2,1)),((0,True),(1,1),(2,1)),((0,1.0),(1,1),(2,1)),((0,0),(1,1),(2,1)),((0,1,4),(1,1),(2,1)),((1,1),(0,-1),(2,1)),((1,1),(2,1),(0,-1)),(ListSubclass([0,1]),(1,1),(2,1))]
    for tree in wrongtrees:yield 'malformed tree',tree,x,3,'signed'
    for v in [None,{},'123',(),(1,2),(1,2,3,4),ListSubclass(x),(True,3,2),(9.0,3,2),(IntSubclass(9),3,2)]:yield 'malformed values',good,v,3,'signed'
    for den in [True,False,1.0,3.0,IntSubclass(3),None,0,2,-3,'3']:yield 'malformed denominator',good,x,den,'signed'
    for profile in [None,{},True,1,StrSubclass('signed'),'count','positive ','SIGNED']:yield 'malformed profile',good,x,3,profile
