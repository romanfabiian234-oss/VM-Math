"""Predeclared generated precision panel; exact oracle used only for fixture probes."""
from hashlib import sha256
import json
from pathlib import Path

from audit_neural_radical_scale import literal
from audit_neural_rational_inequality import point_value
from vm_neural_inequality_oracle import classify_inequality


def make():
    out=[]
    for i,(s,c,k,rel) in enumerate(((2,1,1,"<"),(19,2,3,">="),(37,5,4,"<="),(1700,1,1,"<"),
                 (2500,5,7,">"),(4100,3,2,"<="),(5300,5,4,">="),(6700,4,9,"<"),
                 (8500,7,13,">"),(6700,4,-5,"<="),(9900,4,-4,">="),(12400,0,-5,"<")),1):
        w=literal(s); u=literal(c); v=literal(k)
        lhs,rhs=f"{w}*x",f"({w}*{v})/(x+{u})"
        if i%3==0:
            lhs,rhs=f"(0-({lhs}))",f"(0-({rhs}))"
            rel={"<":">",">":"<","<=":">=",">=":"<="}[rel]
        equation=lhs+rel+rhs
        z=classify_inequality(equation)
        if z["status"]!="solved":raise ValueError("bad generated example")
        holes=["hole" in k.split("+") for k in z["cut_kinds"]]
        xs={str(-c),str(-c-1),str(-c+1),"-17","17","0",*z["samples"]}
        points=[]
        for x in sorted(xs):
            valid,inside=point_value(x,z["cuts"],z["open_truth"],z["cut_truth"],holes)
            points.append(dict(x=x,valid=valid,inside=inside))
        out.append(dict(id=f"inequality-scale-{i:02}",family="integer_scale",inequality=equation,
                        status="solved",points=points))
    return out


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args(); raw=(json.dumps(make(),indent=2)+"\n").encode();a.out.write_bytes(raw)
    print(sha256(raw).hexdigest())
