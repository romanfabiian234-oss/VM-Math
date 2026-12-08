"""Measure TRAIN-only headroom of a future learned rational-proof policy."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

from neural_rational_rewrite_diagnostic import verify
from vm_rational_rewrite_training_diagnostic import training_rows


def matches(row,result):
    status=row["status"]
    if result["status"]!=("multiple" if status=="two" else status):
        return False
    if result["excluded"]!=row["poles"]:
        return False
    if status=="two_irrational":
        left,right=row["answer"]
        r=result["radical"]
        h,x,d=map(Q,right)
        return Q(r["center"])==h and Q(left[0])==h and Q(left[1])==-x and (
            Q(r["coefficient"])**2*Q(r["radicand"])==x*x*d)
    return result["roots"]==row["answer"]


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    u=path.with_suffix(".tmp");u.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n");u.replace(path)


def run(seed,parents,out):
    t,c=perf_counter(),process_time()
    rows=training_rows(seed,parents)
    source=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    summary=Counter();details=[];headroom=set()
    for x in rows:
        # Slot choice is deterministic and query-blind to the answer. The
        # independent generator labels are used only to grade the certificates.
        ordered=[str(z) for z in sorted({Q(-d,a) for side in ("left","right")
                                       for _,_,a,d in x[side] if a})]
        a=[{"op":"clear","pole":p} for p in ordered];finish={"op":"finish"}
        strategy=(("sorted",[ *a,finish]),("reverse",[*reversed(a),finish]))
        outcomes={};status={}
        for name,actions in strategy:
            result=verify(x,actions)
            sd=matches(x,result)
            outcomes[name]=sd
            summary[f"valid_{name}"]+=sd
            summary[f"checks_{name}"]+=result["checks"]
            summary[f"unsafe_{name}"]+=result["status"]!="refused" and not sd
            status[name]=dict(status=result["status"],reason=result.get("reason"))
        bad=verify(x,[{"op":"clear","pole":str(Q(999))},finish])
        summary["wrong_multiplier_rejected"]+=bad["status"]=="refused" and not bad["roots"]
        summary["labelled_pole_traps"]+=bool(x["excluded_roots"])
        if not outcomes["sorted"] and outcomes["reverse"]:headroom.add(x["parent"])
        details.append(dict(id=x["id"],parent=x["parent"],sample_status=x["status"],
                            positive=outcomes,outcomes=status,specified_poles=x["poles"]))
    if any(summary[k] for k in ("unsafe_sorted","unsafe_reverse")):
        raise ValueError("deterministic certificate disagrees with independently compiled labels")
    write(out,dict(results=summary,seed=seed,parents=parents,rows=len(rows),data_sha256=source,
              alternate_order_rescue_parents=len(headroom),gate_for_neural_fit=len(headroom)>=15,
              details=details,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t))
    print(json.dumps(summary))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--parents",type=int,default=64,choices=(64,80))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    a=p.parse_args()
    run(a.seed,a.parents,a.out)
