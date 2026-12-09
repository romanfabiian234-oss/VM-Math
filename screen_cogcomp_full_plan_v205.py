"""Scope author-aligned two-step plans with exact full arithmetic replay."""
import argparse
import ast
from collections import Counter
from decimal import Decimal
from hashlib import sha256
import json
from operator import add,sub,mul
from pathlib import Path
import re
from audit_cogcomp_subtraction_v199 import NUMBER,SOURCE_SHA,norm,context,body_sig,source_overlap
from audit_svamp_two_step_scope_v50 import SERIAL_ZERO
from experiment_queue import atomic

OPS={ast.Add:("+",add),ast.Sub:("-",sub),ast.Mult:("*",mul)}
def literal(node):
    return node.value if isinstance(node,ast.Constant) and type(node.value) is int and node.value>0 else None
def parse(expr):
    if not expr.startswith("X="):return None
    e=SERIAL_ZERO.sub(r"\1",expr[2:])
    if not re.fullmatch(r"[\d\s()+*\-]+",e) or len(e)>80:return None
    try:r=ast.parse(e.strip(),mode="eval").body
    except (SyntaxError,ValueError):return None
    if not isinstance(r,ast.BinOp) or type(r.op) not in OPS:return None
    if isinstance(r.left,ast.BinOp) and literal(r.right) is not None:
        inner,outer,left= r.left,literal(r.right),True
    elif isinstance(r.right,ast.BinOp) and literal(r.left) is not None and not isinstance(r.op,ast.Sub):
        inner,outer,left=r.right,literal(r.left),False
    else:return None
    i,j=literal(inner.left),literal(inner.right)
    if i is None or j is None or type(inner.op) not in OPS or len({i,j,outer})!=3:return None
    iop,f=OPS[type(inner.op)];oop,g=OPS[type(r.op)]
    mid=f(i,j);answer=g(mid,outer) if left else g(outer,mid)
    source_order=(i,j,outer) if left else (outer,i,j)
    return iop+oop,source_order,answer,left
def inspect(src,refs, *, include_rows=False):
    blob=src.read_bytes();assert sha256(blob).hexdigest()==SOURCE_SHA
    rows=json.loads(blob,parse_float=Decimal)
    bodies,full,checksums=source_overlap(refs)
    stats=Counter();families=Counter();seen=set();inventory=[]; private_rows=[]
    for row in rows:
        eqs=row["lEquations"]
        p=parse(eqs[0]) if len(eqs)==1 else None
        if p is None:stats["not_supported_two_step"]+=1;continue
        family,annotation,target,left=p
        s=row["sQuestion"];b,q=context(s)
        nums=[Decimal(m.group()) for m in NUMBER.finditer(s)]
        align=row["lAlignments"]
        if len(nums)!=3 or nums!=row["quants"] or sorted(align)!=[0,1,2] or len(set(nums))!=3:
            stats["not_exact_three_visible_spans"]+=1;continue
        if tuple(nums[i] for i in align)!=annotation or row["lSolutions"]!=[target]:
            stats["alignment_or_exact_replay_mismatch"]+=1;continue
        if not b or not q.rstrip().endswith("?"):
            stats["no_separated_body_query"]+=1;continue
        signature=norm(s); body=body_sig(b)
        if signature in full or body in bodies:
            stats["known_exact_overlap"]+=1;continue
        key=body or signature
        if key in seen:
            stats["repeat_body"]+=1;continue
        seen.add(key);families[family]+=1
        if not left:stats["accepted_commutative_right"]+=1
        inventory.append((row["iIndex"],family,sha256(signature.encode()).hexdigest()))
        private_rows.append((row["iIndex"],s,tuple(nums),tuple(align),family,left,target))
    receipt=dict(examined=len(rows),groups=len(seen),families=families,
                admitted=len(seen)>=30 and sum(n>=5 for n in families.values())>=3,
                counts=stats,reference_checksums=checksums,source_sha256=SOURCE_SHA,
                seal=sha256(json.dumps(inventory).encode()).hexdigest())
    return (receipt,private_rows) if include_rows else receipt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("source","gsm-train","gsm-test","asdiv","svamp","out"):
        p.add_argument("--"+n,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,inspect(a.source,{n:getattr(a,n) for n in ("gsm_train","gsm_test","asdiv","svamp")}))
