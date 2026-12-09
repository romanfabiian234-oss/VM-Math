"""Verify scoped static Lean fixtures without evaluating Lean source."""
import argparse,hashlib,json,re
from fractions import Fraction as Q
from pathlib import Path
from rational_sign import deriv,pgcd,sign,sturm,value,variation

FILES={
 "Var.lean":"349e3b0c88a445f9e9ea909b8a0b5aa05c25eab9",
 "Chain.lean":"b99f255af520028f862cf12c27143d4a8f707540",
 "hex-real-roots.md":"f4bd18331cc1f7a6e55ee20587ded58c0f050f39",
 "LICENSE":"ae692e8485c96530d60d32a896171b7b5b8a6599",
}
P=r"\(DensePoly\.ofCoeffs #\[(.*?)\]\)"
INT=r"\(?(-?\d+)\)?"


def coefficients(z):
    return tuple(int(re.fullmatch(r"\(?\s*(-?\d+)\s*(?:: Int)?\s*\)?",w.strip())[1])
                 for w in z.split(","))


def int_inf(s, side):
    a=[sign(p[-1])*(-1 if side<0 and (len(p)-1)%2 else 1) for p in s]
    return sum(l!=r for l,r in zip(a,a[1:]))


def count(p,l,u,kind="halfopen"):
    if not p or not l<=u:
        raise ValueError("invalid finite domain")
    if l==u:
        return int(kind=="closed" and not value(p,l))
    s=sturm(p)
    v=variation(s,Q(l))-variation(s,Q(u))
    if kind=="closed":
        return v+int(not value(p,l))
    if kind=="open":
        return v-int(not value(p,u))
    if kind!="halfopen":
        raise ValueError("interval mode")
    return v


def qualify(folder):
    data={}
    for f,sha in FILES.items():
        b=(folder/f).read_bytes()
        assert hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()==sha
        data[f]=b.decode()
    assert "Apache License" in data["LICENSE"] and "`(lower, upper]`" in data["hex-real-roots.md"]
    d=data["Var.lean"]
    rows=[]
    for m in re.finditer(r"^example : ZPoly\.sturmCount "+P+
                        r"\s*\(DyadicInterval\.mk \(Dyadic\.ofInt "+INT+r"\) \(Dyadic\.ofInt "+INT+
                        r"\) \(by decide\)\) = (\d+) := by decide",d,re.M):
        p=coefficients(m[1])
        l,u,g=map(int,m.groups()[1:])
        assert l<u
        rows.append(dict(kind="halfopen",line=d.count("\n",0,m.start())+1,degree=len(p)-1,
                         lower=l,upper=u,exact=count(p,l,u)==g,
                         closed_matches=count(p,l,u,"closed")==g,open_matches=count(p,l,u,"open")==g))
    assert len(rows)==4
    for m in re.finditer(r"^example : ZPoly\.rootCount "+P+r" = (\d+) := by decide",d,re.M):
        p=coefficients(m[1])
        s=sturm(p)
        rows.append(dict(kind="whole_line",line=d.count("\n",0,m.start())+1,degree=len(p)-1,
                         exact=int_inf(s,-1)-int_inf(s,1)==int(m[2])))
    assert len(rows)==9
    c=data["Chain.lean"]
    for m in re.finditer(r"^example : ZPoly\.hasSquarefreeSturmChain "+P+r"( = false)? := by decide",c,re.M):
        p=coefficients(m[1])
        # This is a nontrivial-chain test, NOT the mathematical squarefree
        # predicate for a nonzero constant.
        admissible=len(p)>1 and len(pgcd(p,deriv(p)))==1
        rows.append(dict(kind="nontrivial_squarefree_chain",line=c.count("\n",0,m.start())+1,
                         degree=len(p)-1,exact=admissible==(m[2] is None)))
    assert len(rows)==13 and all(x["exact"] for x in rows)
    diagnostics=[]
    for p,l,u,expected in (
      ((1,-2,1),0,1,(1,1,0)),((1,-2,1),1,2,(0,1,0)),
      ((1,-2,1),1,1,(0,1,0)),((-1,0,1),-1,1,(1,2,0)),
    ):
        modes=("halfopen","closed","open")
        got=tuple(count(p,l,u,k) for k in modes)
        assert got==expected
        diagnostics.append(dict(degree=len(p)-1,lower=l,upper=u,counts=dict(zip(modes,got))))
    return dict(verified_source_assertions=len(rows),rows=rows,synthetic_diagnostics=diagnostics,
                authored_finite_boundary_discrepancies=sum(x["kind"]=="halfopen" and not x["closed_matches"] for x in rows),
                source_blobs=FILES,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(qualify(a.source),indent=2,sort_keys=True)+"\n")
