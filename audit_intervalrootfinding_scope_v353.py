"""Source-grounded mathematical root counts, not package-status reclassification."""
import argparse
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path
from audit_rocq_interval_documented_integral_v343 import root, outward
from audit_flyspeck_elementary_box_v336 import log0

BLOB="c0b9c931ce5346731d7728989a8033adcd0fa40a"


def block(source,label,checks):
    k=source.index('@testset "'+label+'"')
    j=source.find('\n@testset "',k+1)
    if j<0:j=len(source)
    s=source[k:j]
    if not all(e in s for e in checks):
        raise ValueError("unexpected source scope "+label)


def cbrt2():
    a,b=Q(1),Q(2)
    for _ in range(64):
        m=(a+b)/2
        if m**3<2:a=m
        else:b=m
    assert a**3<2<b**3
    return a,b


def interval_count(cs,l,u):
    out=0
    for a,b in cs:
        if l<=a<=b<=u:out+=1
        elif u<a or b<l:pass
        else:raise ValueError("root enclosure overlaps boundary")
    return out


def audit(path):
    raw=path.read_bytes()
    assert hashlib.sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest()==BLOB
    s=raw.decode()
    block(s,"Simple tests",["x + zero(x)/x","root_status(only(rts)) == :unknown",
                            "1/(1/(1 + x)*(1 - x))","in_interval(-1, root_region(rts[1]))"])
    block(s,"Multiple roots",["(x-1) * (x^2 - 2)^3 * (x^3 - 2)^4",
                              "g(x) = exp(x) - x - 1","rts[3].status == :unknown"])
    block(s,"Out of domain",["sqrt(x^2 - 4) - 2","root: -6 and 6","interval(-100, 2)",
                              "interval(-100, -1)","interval(-20, 20)","interval(0, 20)","interval(-1, 1)"])
    block(s,"NaN return value",["f1(x) = x^2/x - 1","interval(-2, 2)","!isunique(rts[1])","isunique(rts[2])"])
    block(s,"Root at infinity",["RootProblem(x -> 1/x, interval(1, Inf)","sup(rt.region) == Inf"])
    block(s,"Bisect on error",["x < 1 ? x : x^2","rts[1].status == :unique","rts[2].status == :unknown"])
    # Real roots of the product follow by monotonicity of the cube on R,
    # the two signs of the square root and nonintersection of isolations.
    a,b=root(Q(2))
    prod=[(-b,-a),(Q(1),Q(1)),cbrt2(),(a,b)]
    assert all(v[1]<w[0] for v,w in zip(prod,prod[1:]))
    # sqrt(x²-4)=2 gives x²=8; sign of RHS is already nonnegative.
    # The commented ±6 do not work. Enclosures verify which tested intervals include ±sqrt(8).
    a,b=root(Q(8))
    sroots=[(-b,-a),(a,b)]
    assert 4!=36-4 and a*a<=8<=b*b
    # exp(x)-1-x: vanishes at 0, second derivative >0 globally.
    # Strict supporting tangent inequality thus excludes every other x.
    # log(x): strictly increasing on x>0, log(1)=0; domain applied before count.
    assert log0(Q(1))==(Q(0),Q(0))
    rows=[
        ("removable_zero_disallowed","x+0/x on [-1,1]",0,1,"x≠0 before simplifying"),
        ("double_reciprocal","1/((1/(1+x))*(1-x)) on [-10,10]",0,2,"exclude ±1; x=-1 is numerator zero only after dropping domain"),
        ("factorized_multiplicity","product on [-5,5]",interval_count(prod,-5,5),4,"multiplicities [3,1,4,3]; repeated does not mean multiple distinct roots per box"),
        ("strict_convex_tangent","exp(x)-x-1 on [-5,5]",1,None,"root at 0, curvature is everywhere positive"),
        ("partial_log_domain","log on [-100,2]",interval_count([(Q(1),Q(1))],-100,2),1,"positive-domain slice"),
        ("empty_log_domain","log on [-100,-1]",0,0,"no real points in domain"),
        ("sqrt_symmetric","sqrt(x²-4)-2 on [-20,20]",interval_count(sroots,-20,20),2,"roots ±sqrt(8), not commented ±6"),
        ("sqrt_positive","sqrt(x²-4)-2 on [0,20]",interval_count(sroots,0,20),1,"positive root only"),
        ("sqrt_empty_domain","sqrt(x²-4)-2 on [-1,1]",interval_count(sroots,-1,1),0,"no admissible x²≥4"),
        ("rational_hole_and_true_root","x²/x-1 on [-2,2]",1,2,"x=1 satisfies exact expression, x=0 undefined"),
        ("limit_not_a_point","1/x on [1,+∞)",0,None,"1/x>0 for each finite x"),
        ("branch_error_not_root","x if x<1 else x², on [-10,10]",1,2,"x=0 in first branch; x≥1 gives x²≥1"),
    ]
    assert len(rows)==12
    return dict(git_blob=BLOB, cases=[dict(id=k,scope=sc,ordinary_real_roots=count,
                 package_regression_region_count=n,certificate=cert) for k,sc,count,n,cert in rows],
                exact_diagnostics=len(rows),known_region_count_disagrees=sum(n is not None and n!=c for _,_,c,n,_ in rows),
                comment_conflicts=1,fit_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,required=True)
    a=p.parse_args()
    assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
