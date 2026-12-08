"""Independent annotated trace audit for learned data-dependent flow."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import torch

from audit_adaptive_rational_input import load_stack
from neural_adaptive_control_runtime import _relation,rollout
from train_value_support_verifier import atom


def decode(r):
    sign,word,_=r
    n=int("".join(str(x) for x in word.tolist()),2)
    return -n if sign else n


def traced(events):
    return [{**e,"before":[decode(x) for x in e["before"]],
            "after":[decode(x) for x in e["after"]]} for e in events]


def oracle(table):
    # Diagnostic integration control only: the sole chooser here is the
    # certified comparator, not a trainable branch policy.
    def choose(_,left,right,kind):
        r=_relation(left,right,table)
        return {"lt":r==0,"le":r<=1,"eq":r==1}[kind]
    return choose


def smoke():
    a=12
    rows=[]
    for z,left,right,wanted in (("lower",-3,2,True),("equal",-4,-4,False),("above",4,0,False)):
        program=[dict(address=0,op="branch",kind="lt",left=0,right=1,yes=1,no=2),
                 dict(address=1,op="add",dst=2,left=0,right=1,next=2),
                 dict(address=2,op="halt")]
        row=dict(id=z,parent=z,family="signed_controls",width=a,
                 registers=[left,right,0,0,0,0],entry=0,program=program)
        v=row["registers"];extra=[left,right,left+right,0,0,0] if wanted else v
        t=[dict(address=0,op="branch",before=v,after=v,next=1 if wanted else 2,branch=wanted)]
        if wanted:t.append(dict(address=1,op="add",before=v,after=extra,next=2,branch=None))
        t.append(dict(address=2,op="halt",before=extra,after=extra,next=None,branch=None))
        row.update(final=extra,trace=t,status="halted")
        rows.append(row)
    return rows


def width_stress(rows,width):
    """Derive two transparent metamorphic twins; never selected by inference."""
    maxv=max(abs(x) for r in rows for e in r["trace"] for x in (*e["before"],*e["after"]))
    limit=(1<<(width-1))-1
    mult=(limit//max(1,maxv))|1
    if mult*maxv>limit:mult-=2
    if mult<3:raise ValueError("fixture cannot form a numerically stronger stress split")
    wider=[]
    for sign in (1,-1):
        p=mult*sign;suffix="pos" if sign>0 else "neg"
        def project(xs):return [p*v for v in xs]
        for original in rows:
            shape=[]
            for z in original["program"]:
                if sign<0 and z["op"]=="branch" and z["kind"] in ("lt","le"):
                    shape.append(dict(z,left=z["right"],right=z["left"]))
                else:shape.append(dict(z))
            y=dict(original,id=original["id"]+"-"+suffix,parent=original["parent"]+"-"+suffix,
                width=width,program=shape,registers=project(original["registers"]),final=project(original["final"]),
                trace=[dict(e,before=project(e["before"]),after=project(e["after"])) for e in original["trace"]])
            wider.append(y)
    return wider,mult


def run(a):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    begin=process_time()
    if a.smoke:
        rows=smoke();digest=None
    elif a.fixture is not None:
        b=a.fixture.read_bytes();digest=sha256(b).hexdigest()
        if a.fixture_sha!=digest:raise ValueError("independent control fixture changed")
        rows=json.loads(b)["rows"]
        if not 12<=len(rows)<=24:raise ValueError("independent held inventory out of scope")
    else:
        from vm_adaptive_control_program_data import development_rows
        rows=development_rows(a.seed,a.parents)
        digest=sha256(json.dumps(rows,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    scale=None
    if a.scale_stress:
        if a.fixture is None or a.smoke:raise ValueError("stress derived from a sealed fixture only")
        rows,scale=width_stress(rows,a.stress_width)
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    weights=None;meta=None
    if a.weights is None:
        pick=oracle(backend[0]);m=None
    else:
        from train_neural_adaptive_control import load_router,predict
        m,meta=load_router(a.weights);pick=predict
        if a.projected:
            from verify_neural_adaptive_router_transitions import load_projected_router,predict_projected
            m=load_projected_router(a.weights);pick=predict_projected
        weights=sha256(a.weights.read_bytes()).hexdigest()
        if meta["seed"]!=a.seed:raise ValueError("wrong adaptive runtime seed")
    summary=defaultdict(Counter); details=[];parents=defaultdict(list)
    for row in rows:
        start=perf_counter()
        y=rollout(row,backend,routes,m,pick,trace=True,width_cap=24 if a.scale_stress and a.stress_width==24 else 16,integer_only=a.integer_only)
        sm=perf_counter()-start
        r=y["registers"]
        j=traced(y["trace"])
        expected=row["trace"]
        same=y["status"]==row["status"] and r is not None and [decode(x) for x in r]==row["final"] and j==expected
        wrong=y["status"]=="halted" and not same
        if y["status"]=="refused" and r is not None:raise ValueError("partial register result exposed")
        if a.smoke:
            # Force exactly the wrong predicate; the verifier must refuse atomically.
            bad=rollout(row,backend,routes,None,lambda _,l,r,k:not oracle(backend[0])(None,l,r,k))
            if (bad["status"],bad["reason"],bad["registers"])!=("refused","unverified_neural_branch",None):
                raise ValueError("branch guard did not catch deliberate false proposal")
        for k in ("total",row["family"]):
            summary[k].update(rows=1,exact=same,wrong=wrong,refused=y["status"]=="refused",
                 steps=y["steps"],branches=y["branches"],alu=y["learned_alu_dispatches"],wall_seconds=sm)
        parents[row["parent"]].append(same)
        details.append(dict(id=row["id"],parent=row["parent"],family=row["family"],status=y["status"],
                    reason=y["reason"],exact=same,wrong_accepted=wrong,expected_steps=len(expected),
                    completed_steps=len(j),observed_branch_steps=y["branches"]))
    pairs=dict(parents=len(parents),complete=sum(all(h) for h in parents.values()))
    s=summary["total"]
    atom(a.out,dict(results=summary,details=details,pairs=pairs,weights_sha256=weights,
                    fixture_sha256=digest,seed=a.seed,config=meta,gate=s["wrong"]==0 and 100*pairs["complete"]>=95*pairs["parents"],
                    smoke=a.smoke,scale_stress_factor=scale,stress_width=None if scale is None else a.stress_width,projected=a.projected,integer_only=a.integer_only,cpu_seconds=process_time()-begin))
    print(json.dumps(dict(summary=summary,pairs=pairs)))
    if a.smoke and s["exact"]!=s["rows"]:raise ValueError("signed learned stack failed control smoke")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--weights",type=Path)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    p.add_argument("--parents",type=int,default=12)
    p.add_argument("--seed",type=int,required=True,choices=(37,83))
    p.add_argument("--scale-stress",action="store_true")
    p.add_argument("--stress-width",type=int,choices=(16,24),default=16)
    p.add_argument("--integer-only",action="store_true")
    p.add_argument("--projected",action="store_true")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    run(p.parse_args())
