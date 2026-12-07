"""Validated opt-in JSON bridge for certified linear observations."""
import re
from linear_goal import solve,verify
from measured_range import Observation
from noise_feasible import project_goal,check_projected

NAME=re.compile(r"[a-zA-Z][a-zA-Z_0-9]{0,19}")
UNITS=frozenset(("unit","g","kg","mm","cm","m","s","min","h","cent","dollar"))


def run(spec,number):
    v=spec["variables"]
    if (not isinstance(v,list) or not 1<=len(v)<=6
        or any(not isinstance(x,str) or not NAME.fullmatch(x) for x in v)
        or len(set(v))!=len(v)):
        raise ValueError("1–6 uniquely declared variables required")
    types=spec["unit"]
    if not isinstance(types,str) or types not in UNITS:
        raise ValueError("one declared common unit required")
    idx={name:i for i,name in enumerate(v)}
    def co(out):
        if not isinstance(out,dict) or not set(out)<=idx.keys():
            raise ValueError("unknown variable or malformed coefficients")
        return {idx[k]:number(value) for k,value in out.items()}
    eq=spec.get("known",[])
    obs=spec["observations"]
    if not isinstance(eq,list) or not isinstance(obs,list) or len(eq)+len(obs)>12:
        raise ValueError("at most 12 observations/equalities")
    def check(row,keys):
        if not isinstance(row,dict) or set(row)!=set(keys):
            raise ValueError("invalid row fields")
    known=[]
    measurements=[]
    for x in eq:
        check(x,("terms","equals"))
        known.append((co(x["terms"]),number(x["equals"])))
    for x in obs:
        check(x,("terms","reading","radius"))
        measurements.append(Observation(co(x["terms"]),number(x["reading"]),number(x["radius"])))
    goal=co(spec["target"])
    try:
        n=len(v)
        result=project_goal(n,known,measurements,goal,cap=12000)
        if result.status=="resource_bound":
            return dict(status="unresolved",reason="work bound reached",verified=False)
        if not check_projected(n,known,measurements,goal,result):
            return dict(status="unresolved",reason="certificate did not replay",verified=False)
        if result.status=="infeasible":
            return dict(status="inconsistent",verified=True,unit=types)
        lo,hi=result.lower,result.upper
        if lo is None and hi is None:
            all_rows=tuple((row,0) for row,rhs in known)+tuple((x.row,0) for x in measurements)
            null=solve(n,all_rows,goal)
            if null.status=="underdetermined" and verify(n,all_rows,goal,null):
                return dict(status="unbounded",verified=True,unit=types)
            return dict(status="unresolved",reason="unboundedness not certified",verified=False)
        if lo is None or hi is None:
            return dict(status="unresolved",reason="one endpoint not certified",verified=False)
        if lo==hi:
            return dict(status="exact",value=str(lo),verified=True,unit=types)
        return dict(status="range",minimum=str(lo),maximum=str(hi),verified=True,unit=types)
    except OverflowError:
        return dict(status="unresolved",reason="exact arithmetic bound reached",verified=False)
