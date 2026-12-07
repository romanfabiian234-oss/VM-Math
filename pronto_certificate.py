"""Independently check resolutions by validating DPLL decision trees."""
from dataclasses import dataclass
from pronto_sat import Cap


@dataclass(frozen=True)
class Certificate:
    satisfied:bool
    tree:tuple | None
    model:frozenset[int]
    nodes:int


def build(clauses,variables,*,budget=18_000):
    cnf=tuple(clauses)
    n=0
    def visit(remaining,chosen):
        nonlocal n
        n+=1
        if n>budget:
            raise Cap('certificate generation cap')
        if not remaining:
            complete=frozenset(chosen|{-j for j in range(1,variables+1) if j not in chosen and -j not in chosen})
            return True,complete
        j,k=min(remaining,key=lambda z:(len(z[1]),z[0]))
        if not k:
            return False,('conflict',j)
        a=min(k)
        def take(lit):
            return visit(tuple((i,set_-{-lit}) for i,set_ in remaining if lit not in set_),chosen|{lit})
        if len(k)==1:
            ok,value=take(a)
            return (True,value) if ok else (False,('unit',a,j,value))
        v=abs(a)
        ack,left=take(v)
        if ack:return True,left
        ack,right=take(-v)
        if ack:return True,right
        return False,('branch',v,left,right)
    ok,res=visit(tuple(enumerate(cnf)),set())
    return Certificate(ok,None if ok else res,res if ok else frozenset(),n)


def check(clauses,variables,evidence,*,budget=30_000):
    if (type(variables) is not int or variables<0 or
        any(type(v) is not int or v==0 or abs(v)>variables for c in clauses for v in c)):
        return False
    if evidence.satisfied:
        evidence_model=evidence.model
        return (len(evidence_model)==variables and
                all((i in evidence_model)!=(-i in evidence_model) for i in range(1,variables+1)) and
                all(any(v in evidence_model for v in r) for r in clauses))
    work=0
    def verify(tree,chosen):
        nonlocal work
        work+=1
        if work>budget or not isinstance(tree,tuple) or not tree:
            return False
        if tree[0]=='conflict' and len(tree)==2:
            j=tree[1]
            return type(j) is int and 0<=j<len(clauses) and all(-a in chosen for a in clauses[j])
        if tree[0]=='unit' and len(tree)==4:
            _,v,j,sub=tree
            if (type(v) is not int or not 0<abs(v)<=variables or v in chosen or -v in chosen or
                    type(j) is not int or not 0<=j<len(clauses)):
                return False
            return v in clauses[j] and all(-a in chosen for a in clauses[j] if a!=v) and verify(sub,chosen|{v})
        if tree[0]=='branch' and len(tree)==4:
            _,v,left,right=tree
            return (type(v) is int and 0<v<=variables and v not in chosen and -v not in chosen and
                    verify(left,chosen|{v}) and verify(right,chosen|{-v}))
        return False
    try:
        return verify(evidence.tree,frozenset())
    except RecursionError:
        return False
