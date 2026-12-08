"""Offline exact residue-separation diagnostic; never used for model inference."""
import argparse
import ast
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from time import perf_counter,process_time

from audit_neural_masked_polynomial import MASK,interpret
from train_value_support_verifier import atom


FIELDS=(17,31)
SCOPE="offline exact arithmetic capacity check only; not learned ranking, solver or deployment"


def residue(q,p):
    d=q.denominator%p
    return None if not d else (q.numerator%p)*pow(d,-1,p)%p


def audit_row(row):
    slots=list(map(int,MASK.findall(row["skeleton"])))
    if (sorted(slots)!=list(range(len(slots))) or len(slots) not in (5,6)
            or row["choices"]!=["+","-","*"]):
        raise ValueError("unsupported fixed diagnostic domain")
    legal=list(product(row["choices"],repeat=len(slots)))
    obs=[(Q(z["x"]),Q(z["y"])) for z in row["observations"]]
    if not 2<=len(obs)<=4:
        raise ValueError("need two fixed observations")
    # The information that can be represented by F17/F31 when a supplied
    # input denominator admits an inverse. Unknowns never eliminate a vector.
    anchors=[(x,y,p,residue(y,p)) for x,y in obs[:2] for p in FIELDS if residue(x,p) is not None
             and residue(y,p) is not None]
    actual=[]
    kept=[]
    for v in legal:
        t=ast.parse(MASK.sub(lambda m:v[int(m[1])],row["skeleton"]),mode="eval").body
        ys={x:interpret(t,x) for x,_ in obs}
        if all(ys[x]==y for x,y in obs):
            actual.append(v)
        if all(residue(ys[x],p) in (z,None) for x,_,p,z in anchors):
            kept.append(v)
    expected={tuple(x) for x in row["answers"]}
    status="none" if not actual else "unique" if len(actual)==1 else "ambiguous"
    if expected!=set(actual) or status!=row["status"]:
        raise ValueError("exact independent answers disagree "+row["id"])
    if not expected<=set(kept):
        raise ValueError("exact residue matcher discarded a true witness")
    p=min((kept.index(x)+1 for x in actual),default=None)
    return dict(id=row["id"],family=row["family"],slots=len(slots),status=status,legal=len(legal),
                usable_anchor_terms=len(anchors),survivors=len(kept),witnesses=len(actual),
                coincident_nonwitnesses=len(kept)-len(actual),first_witness_rank_in_kept=p,
                top8_oracle_ceiling_hit=p is not None and p<=8)


def main(a):
    raw=a.fixture.read_bytes()
    pin=sha256(raw).hexdigest()
    if pin!=a.expect_sha:raise ValueError("sealed diagnostic panel")
    z=json.loads(raw)["rows"]
    if len(z)!=18 or len({r["id"] for r in z})!=18:
        raise ValueError("unexpected OOD residue inventory")
    t=perf_counter();c=process_time()
    rows=[audit_row(r) for r in z]
    groups={}
    for n in (5,6):
        group=[r for r in rows if r["slots"]==n]
        good=[r for r in group if r["witnesses"]]
        groups[str(n)]=dict(n=len(group),positive=len(good),candidate_count=sum(x["legal"] for x in group),
                 survivors=sum(x["survivors"] for x in group),exact_witnesses=sum(x["witnesses"] for x in group),
                 nonwitness_survivors=sum(x["coincident_nonwitnesses"] for x in group),
                 top8_hit=sum(x["top8_oracle_ceiling_hit"] for x in good),
                 unsupported_anchor_terms=sum(4-x["usable_anchor_terms"] for x in group))
    result=dict(scope=SCOPE,fixture_sha256=pin,fields=FIELDS,fixed_observations=2,
                results=groups,details=rows,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t)
    atom(a.out,result)
    print(json.dumps(dict(results=groups,scope=SCOPE)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    main(p.parse_args())
