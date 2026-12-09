"""Check physical DRAW coefficient alignment and exact affine replay."""
import argparse
import ast
from collections import Counter
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile
from audit_cogcomp_subtraction_v199 import norm,source_overlap,context,body_sig
from experiment_queue import atomic

PREFIX="0.7 - release/"
SHA="de415ed5d7182c6b4000ec648fbb57b19345f2adc67a69cd95e09912534ec92f"
DEC=re.compile(r"[+-]?\d+(?:\.\d+)?")
V={'m','n'}

def parse(eq):
    if eq.count("=")!=1 or not re.fullmatch(r"[a-z\d .+*/()=\-]+",eq) or len(eq)>200:
        raise ValueError("equation")
    return [ast.parse(x.strip(),mode="eval").body for x in eq.split("=")]

def affine(n,vals):
    z=Fraction(0)
    if isinstance(n,ast.Name):
        if n.id=="m":return Fraction(1),z,z
        if n.id=="n":return z,Fraction(1),z
        return z,z,vals[n.id]
    if isinstance(n,ast.Constant) and type(n.value) is int:
        return z,z,Fraction(n.value)
    if isinstance(n,ast.UnaryOp) and type(n.op) in (ast.USub,ast.UAdd):
        a=affine(n.operand,vals);return tuple(-x for x in a) if isinstance(n.op,ast.USub) else a
    if not isinstance(n,ast.BinOp):raise ValueError("node")
    a=affine(n.left,vals);b=affine(n.right,vals)
    if isinstance(n.op,ast.Add):return tuple(x+y for x,y in zip(a,b))
    if isinstance(n.op,ast.Sub):return tuple(x-y for x,y in zip(a,b))
    if isinstance(n.op,ast.Mult):
        if a[0]==a[1]==0:return tuple(a[2]*x for x in b)
        if b[0]==b[1]==0:return tuple(b[2]*x for x in a)
    if isinstance(n.op,ast.Div) and b[0]==b[1]==0 and b[2]!=0:
        return tuple(x/b[2] for x in a)
    raise ValueError("non-affine")

def solve(eqs,vals):
    rows=[tuple(a-b for a,b in zip(affine(x,vals),affine(y,vals))) for x,y in eqs]
    if len(rows)==1:
        a,b,c=rows[0]
        if (a==0)==(b==0):raise ValueError("arity")
        return [-c/(a or b)]
    if len(rows)==2:
        (a,b,c),(d,e,f)=rows
        det=a*e-b*d
        if det==0:raise ValueError("degenerate")
        return [(b*f-c*e)/det,(c*d-a*f)/det]
    raise ValueError("arity")

def shape(eqs):
    params={};variables={}
    def t(n):
        if isinstance(n,ast.Name):
            d=variables if n.id in V else params
            return ("unknown" if d is variables else "coef",d.setdefault(n.id,len(d)))
        if isinstance(n,ast.Constant):return ("fixed",str(n.value))
        if isinstance(n,ast.BinOp):return (type(n.op).__name__,t(n.left),t(n.right))
        if isinstance(n,ast.UnaryOp):return (type(n.op).__name__,t(n.operand))
        raise ValueError("node")
    return tuple(tuple(t(n) for n in e) for e in eqs)

def direct(eqs):
    if len(eqs)!=1:return False
    l,r=eqs[0]
    if not isinstance(l,ast.Name) or l.id not in V:l,r=r,l
    leaves=[x.id for x in ast.walk(r) if isinstance(x,ast.Name)]
    return (isinstance(l,ast.Name) and l.id in V and len(set(leaves))==len(leaves)==3
            and not set(leaves)&V and not any(isinstance(x,ast.Constant) for x in ast.walk(r))
            and sum(isinstance(x,ast.BinOp) for x in ast.walk(r))==2
            and all(type(x.op) in (ast.Add,ast.Sub,ast.Mult) for x in ast.walk(r) if isinstance(x,ast.BinOp)))

def alignment(r):
    if r["Equiv"]:raise ValueError("ambiguity")
    ss=[x.split() for x in re.split(r"\s+[.!?]\s+",r["sQuestion"].strip())]
    vals={};seen=set()
    for k in r["Alignment"]:
        i,j,name=k["SentenceId"],k["TokenId"],k["coeff"]
        if not 0<=i<len(ss) or not 0<=j<len(ss[i]) or name in vals or (i,j) in seen or name in V:
            raise ValueError("anchor")
        w=ss[i][j].replace(",","")
        if not DEC.fullmatch(w) or Fraction(w)!=Fraction(k["Value"]):raise ValueError("anchor")
        vals[name]=Fraction(w);seen.add((i,j))
    if len(vals)<2:raise ValueError("arity")
    return vals

def inspect(a):
    blob=a.source.read_bytes();assert sha256(blob).hexdigest()==SHA
    import io
    with ZipFile(io.BytesIO(blob)) as z:
        allrows=json.loads(z.read(PREFIX+"draw.json"),parse_float=Decimal)
        ids={k:set(map(int,z.read(PREFIX+f"draw-{k}.txt").split())) for k in ("train","dev","test")}
    assert len(allrows)==1000 and [len(x) for x in ids.values()]==[600,199,200]
    assert all(not (x&y) for i,x in enumerate(ids.values()) for y in list(ids.values())[i+1:])
    oldbody,oldfull,ref=source_overlap({k:getattr(a,k) for k in ("gsm_train","gsm_test","asdiv","svamp")})
    counts={k:Counter() for k in ("train","dev")};groups={k:{} for k in counts};train_forms=set()
    for split,ct in counts.items():
        for r in allrows:
            if r["iIndex"] not in ids[split]:continue
            ct["examined"]+=1
            p=r["sQuestion"]
            q=norm(p); b=body_sig(context(p)[0])
            if q in oldfull or b in oldbody:
                ct["known_exact_overlap"]+=1;continue
            try:val=alignment(r)
            except (ValueError,KeyError,TypeError):ct["nonunique_or_unverified_decimal_anchor"]+=1;continue
            try:
                eqs=[parse(x) for x in r["Template"]]
                used={x.id for e in eqs for y in e for x in ast.walk(y) if isinstance(x,ast.Name)}-V
                if used!=set(val):raise ValueError("unused/missing label")
                y=sorted(solve(eqs,val))
                gold=sorted(Fraction(x) for x in r["lSolutions"])
                if len(y)!=len(gold) or any(abs(a-b)>Fraction(1,100000000) for a,b in zip(y,gold)):
                    raise ValueError("answer")
                t=shape(eqs)
            except (ValueError,SyntaxError,KeyError,ZeroDivisionError,TypeError):
                ct["not_unique_affine_replay"]+=1;continue
            if q in groups[split] or (split=="dev" and q in groups["train"]):
                ct["masked_duplicate"]+=1;continue
            groups[split][q]=(t,r["iIndex"])
            ct["unique_affine"]+=1;ct["direct_two_step"]+=direct(eqs)
            if split=="train":train_forms.add(t)
            elif t not in train_forms:ct["template_disjoint_affine"]+=1
    dev={t for t,_ in groups["dev"].values()}-train_forms
    return dict(admitted=counts["train"]["unique_affine"]>=80 and counts["dev"]["template_disjoint_affine"]>=25 and len(dev)>=5,
                counts=counts,fit_templates=len(train_forms),fresh_dev_templates=len(dev),source_sha256=SHA,reference_checksums=ref,
                seals={k:sha256(repr(sorted((sha256(q.encode()).hexdigest(),t,i) for q,(t,i) in s.items())).encode()).hexdigest() for k,s in groups.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for x in ("source","gsm-train","gsm-test","asdiv","svamp","out"):
        p.add_argument("--"+x,type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,inspect(a))
