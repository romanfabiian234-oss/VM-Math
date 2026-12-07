"""Ablate exact linear premises independently of the polynomial solver."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import json
from pathlib import Path
import re
import resource
import time
from expression_eval import Unsupported
from linear_external import sample
from polynomial_scope import solve,code,polynomial
from polynomial_verified import narrow


def item(q,g,mode):
    try:
        _,cert,var,p=solve(q,mode)
        if var is not None:
            names=set(re.findall("[A-Za-z]",g))
            if len(names)!=1:raise Unsupported("reference_format")
            right=narrow(polynomial(code(g,next(iter(names)),{},{}),{}))==p
        else:
            right=[x for x,_ in cert]==sorted({Q(x.strip()) for x in g.split(",")})
        return ("right" if right else "wrong"),""
    except (Unsupported,ArithmeticError,ValueError) as e:
        return "refused",str(e) if isinstance(e,Unsupported) else type(e).__name__


def run():
    start=time.process_time()
    panels={}
    for seed in (31573,87961):
        rows,metadata=sample(seed,180,"polynomial_roots_composed")
        stats={}
        predictions={}
        for mode in (0,1,2):
            t=time.perf_counter()
            rs=[item(q,g,mode) for q,g in rows]
            c=Counter(x for x,_ in rs)
            c.update("reason_"+why for s,why in rs if s=="refused")
            stats[mode]={"counts":c,"wall_s":time.perf_counter()-t}
            predictions[mode]=[s for s,_ in rs]
        panels[seed]={"source":metadata,"n":len(rows),"metrics":stats,
                      "base_to_full":Counter(a+"->"+b for a,b in zip(predictions[0],predictions[2],strict=True))}
    return {"panels":panels,"cpu_s":time.process_time()-start,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")
