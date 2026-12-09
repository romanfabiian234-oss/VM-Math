"""Qualify bounded, inert proof traces, not Lean semantic checking."""
import argparse,re
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
from audit_authored_lean_pair_v279 import PIN,read_sheets,check as check_base,shape
from experiment_queue import atomic
ATOM=re.compile(r"[A-Za-z][A-Za-z0-9_']*")
RULES={'mul_comm':2,'mul_assoc':3,'add_comm':2,'add_assoc':3,'mul_add':3,'add_mul':3,
       'zero_add':1,'add_zero':1,'one_mul':1,'mul_one':1,'zero_mul':1,'mul_zero':1}
OPS={'+','*','=','(',')','0','1'}
def signature(tokens):
    """Explicit single-letter typed real/nat/int binders and arithmetic equality only."""
    work=list(tokens);names=[]
    domain=None
    while work and work[0]=='(':
        try:i=work.index(')')
        except ValueError:return
        r=work[1:i]
        if len(r)<3 or r[-2]!=':' or r[-1] not in ('ℝ','ℕ','ℤ','ℚ'):break
        if any(not (ATOM.fullmatch(n) and len(n)==1) for n in r[:-2]):return
        if domain and domain!=r[-1]:return
        domain=r[-1]; names.extend(r[:-2]);del work[:i+1]
    if not names or len(names)!=len(set(names)) or not work or work.pop(0)!=':':return
    if work.count('=')!=1 or any(n not in OPS and n not in names for n in work):return
    nameset=set(names); bind={}
    def norm(k):
        if k not in nameset:return k
        if k not in bind:bind[k]=f'X{len(bind)}'
        return bind[k]
    # Goal shape includes role order, not variable names or unused quantified letters.
    return (domain,*[norm(k) for k in work]),set(names)
def rewrites(proof,names):
    pos=0;out=[]
    rx=re.compile(r'\s*rw\s*\[([^\[\]]*)\]')
    while proof[pos:].strip():
        m=rx.match(proof,pos)
        if not m:return
        for part in m[1].split(','):
            q=part.strip().split()
            if not q:return
            rev=q[0]=='←'
            if rev:q=q[1:]
            if not q or q[0] not in RULES:return
            # Only fully positional known variables or constants; no search/implicit matching.
            if len(q)!=1+RULES[q[0]] or any(a not in names|{'0','1'} for a in q[1:]):return
            out.append((q[0],rev))
        pos=m.end()
    return out if len(out)>=2 else None
def scan(p):
    sigs=set(); good=defaultdict(set); narrow=defaultdict(set); cnt=Counter()
    for (g,_),side in read_sheets(p,full=True).items():
        for vals in side.values():
            for _,k,*_ in vals:
                a=signature(k)
                if a:sigs.add(a[0])
        if set(side)!={False,True}:continue
        exercises={(n,k) for n,k,placeholder,*_ in side[False] if placeholder}
        for n,k,placeholder,steps,rw,proof in side[True]:
            if (n,k) not in exercises or placeholder or steps<2:continue
            v=signature(k)
            if not v:continue
            a,names=v;good[a].add(g); cnt['bound equality rows']+=1
            r=rewrites(proof,names)
            if r:narrow[a].add(g);cnt['strict explicit rewrite rows']+=1
    return sigs,good,narrow,dict(cnt)
def compare(root):
    x,y=map(lambda f:scan(root/f),PIN)
    def row(cur,other):
        a,g,r,c=cur
        clean=set(g)-other[0]; explicit=set(r)-other[0]
        return dict(total_bound_shapes=len(a),bound_multistep_shapes=len(g),bound_multistep_after_dedup=len(clean),
           strict_explicit_after_dedup=len(explicit),strict_groups=len({v for k in explicit for v in r[k]}),counts=c,
           strict_shape_seal=sha256(repr(sorted(explicit)).encode()).hexdigest())
    return dict(mil=row(x,y),imperial=row(y,x),alpha_goal_overlap=len(x[0]&y[0]),
         fit_admitted=False,kernel_executed=False,input_sha256=PIN,
         scope='only explicit scalar equality with tiny fully-instantiated rewrite fragment, no code executed; no score')
def check():
    check_base()
    a=signature(shape('(a b : ℝ) : b * a = a * b'))
    b=signature(shape('(x y : ℝ) : y * x = x * y'))
    assert a and b and a[0]==b[0]
    assert len(rewrites('\n  rw [mul_comm a b, ← mul_comm b a]',a[1]))==2
    assert rewrites('rw [mul_comm]; exact rfl',a[1]) is None
    assert signature(shape('(a : ℝ) (b : ℕ) : a = b')) is None
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();check();atomic(a.out,compare(a.source))
