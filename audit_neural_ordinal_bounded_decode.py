"""Paired exact-decision decoder audit on frozen learned receipts and adversaries."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from random import Random
from statistics import median
import struct
from tempfile import NamedTemporaryFile
from time import perf_counter,process_time


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def next32(x,positive):
    x=f32(x)
    if x==0:
        return struct.unpack("<f",struct.pack("<I",1 if positive else 0x80000001))[0]
    bits=struct.unpack("<I",struct.pack("<f",x))[0]
    return struct.unpack("<f",struct.pack("<I",bits+(1 if (x>0)==positive else -1)))[0]


def adversaries(grid):
    """Prespecified ULP stresses, scales, thresholds on both sides, and continuum."""
    out=[]
    def add(family,c,s,p=.5):
        out.append(dict(family=family,center=f32(c),scale=f32(s),threshold=p,cap=31))
    scales=(2**-20,.015625,.1,.4,1.,4.,16.,64.,1024.,2**16)
    for center in (-31.5,-31.,-30.5,-23.5,-7.5,-2.5,-.5,0.,.5,1.5,7.5,24.5,30.5,31.,31.5):
        for scale in scales:
            for shifted in (next32(center,False),center,next32(center,True)):
                add("ties_and_boundaries",shifted,scale)
    r=Random(617436)
    for _ in range(192):
        add("continuum",r.uniform(-32,32),2**r.uniform(-18,16),r.choice((.05,.27,.5,.75,.95)))
    for c in (-30.875,-7.125,-.49999,-.125,.49999,9.34375,30.625):
        for scale in (.05,.8,2.5,37.,512.):
            b=grid(f32(c),f32(scale),cap=31,threshold=.5)
            p=b.get("probability")
            if p is None or not 0<p<1:continue
            for t in (next32(p,False),p,next32(p,True)):
                if 0<t<=1:add("confidence_threshold_ulp",c,scale,t)
    return out


def require_case(item):
    ci,sc,p,cap=(item[k] for k in ("center","scale","threshold","cap"))
    if any(type(v) not in (int,float) or not isfinite(v) for v in (ci,sc,p)) or not 0<p<=1:
        raise ValueError("invalid finite receipt point")
    if type(cap) is not int or not 1<=cap<=31:
        raise ValueError("invalid fixed class radius")
    return f32(ci),f32(sc),cap,p


def read_trace(trace,*,family,source_id=None):
    cases=[]
    for ix,event in enumerate(trace):
        if ("latent_center" in event)!=("ordinal_scale" in event):
            raise ValueError("incomplete learned value receipt")
        if "latent_center" not in event:
            # A guard or input rejection did no decoder work. Do not
            # silently convert that into a fabricated center observation.
            continue
        ce,sc=event["latent_center"],event["ordinal_scale"]
        if type(ce) not in (int,float) or type(sc) not in (int,float):
            raise ValueError("invalid numeric receipt")
        cases.append(dict(family=family,center=ce,scale=sc,threshold=.50,cap=31,step=ix+1,source_id=source_id))
    return cases


def check_pair(grid,bounded,rows, *, repeats=3):
    if not 1<=repeats<=7 or not rows:
        raise ValueError("invalid paired run inventory")
    prepared=[require_case(r) for r in rows]
    families=defaultdict(list)
    for i,row in enumerate(rows):
        families[row["family"]].append(i)
    def call(f, p):
        x,s,cap,t=p
        return f(x,s,cap=cap,threshold=t)
    # Collect exact outcomes once, not interleaved with timing measurement.
    baseline=[call(grid,p) for p in prepared]
    candidate=[call(bounded,p) for p in prepared]
    totals=defaultdict(Counter); discrepancies=[]
    for i,(a,b) in enumerate(zip(baseline,candidate,strict=True)):
        k=(a["status"],a["choice"],a["accepted"])
        z=(b["status"],b["choice"],b["accepted"])
        family=rows[i]["family"]
        ascore,bscore=a["scored"],b["scored"]
        if (type(ascore) is not int or type(bscore) is not int or
            not 0<=ascore<=2*prepared[i][2]+1 or bscore<0):
            raise ValueError("bounded decoder work receipt has impossible count")
        for group in ("total",family):
            totals[group].update(cases=1,parity=k==z,choice_parity=k[1]==z[1],
                    acceptance_parity=k[2]==z[2],status_parity=k[0]==z[0],
                    baseline_accepted=bool(k[2]),candidate_accepted=bool(z[2]),
                    false_accept=bool(z[2] and not k[2]),false_refuse=bool(k[2] and not z[2]),
                    baseline_scored=ascore,candidate_scored=bscore,fallback=b["fell_back"],
                    decision_changes=k!=z,baseline_grid_scores=a.get("grid_scores",0),
                    candidate_grid_scores=b.get("grid_scores",0),
                    candidate_local_exponentials=b.get("local_exponentials",0),
                    candidate_tail_expm1=b.get("tail_expm1_evaluations",0))
        if k!=z:
            discrepancies.append(dict(index=i,family=family,center=prepared[i][0],scale=prepared[i][1],
                                      cap=prepared[i][2],threshold=prepared[i][3],baseline=k,candidate=z))
    # Same caller/inputs, alternate A->B and B->A on warmed complete batches.
    timings=defaultdict(lambda:defaultdict(list))
    for name,ixs in [("total",list(range(len(rows)))),*families.items()]:
        data=[prepared[i] for i in ixs]
        for f in (grid,bounded):
            for t in data[:min(len(data),12)]:call(f,t)
        for j in range(repeats):
            order=(("grid",grid),("bounded",bounded)) if j%2==0 else (("bounded",bounded),("grid",grid))
            for label,f in order:
                c,w=process_time(),perf_counter()
                for t in data:call(f,t)
                timings[name][label].append(dict(cpu_seconds=process_time()-c,wall_seconds=perf_counter()-w))
    for name,parts in timings.items():
        for label, measurements in parts.items():
            for axis in ("cpu_seconds","wall_seconds"):
                totals[name][f"{label}_median_{axis}"]=median(m[axis] for m in measurements)
        for axis in ("cpu_seconds","wall_seconds"):
            b=totals[name][f"bounded_median_{axis}"]
            a=totals[name][f"grid_median_{axis}"]
            totals[name][f"grid_over_bounded_{axis}"]=a/b if b else None
    return dict(results=totals,timing=dict(timings),discrepancies=discrepancies,
                gate_exact_decision=not discrepancies, repeats=repeats)


def sealed(path,sha):
    raw=path.read_bytes()
    if len(raw)>4_000_000 or sha256(raw).hexdigest()!=sha:
        raise ValueError("sealed source digest differs")
    return raw


def collect_learned(weights,fixture,fixture_sha):
    """Collect each value decoder invocation on the original causal wide path."""
    from audit_neural_hidden_rule_ordinal_chain import canonical_public
    from neural_hidden_rule_ordinal_chain import execute
    from train_neural_hidden_rule_ordinal_atoms import load_model

    raw=json.loads(sealed(fixture,fixture_sha))
    panel=raw["rows"] if isinstance(raw,dict) else raw
    cases, provenance=[], []
    seeds=set()
    for item in weights:
        role,seed,digest,path=item.split(":",3)
        path=Path(path)
        seed=int(seed)
        if not role or seed not in (37,83) or (role,seed) in seeds:
            raise ValueError("invalid or duplicate learned receipt seed")
        seeds.add((role,seed))
        sealed(path,digest)
        model,cfg=load_model(path)
        if cfg["seed"]!=seed:raise ValueError("checkpoint seed disagrees")
        stop=Counter(); trace_rows=models=0
        family=f"learned:{role}:{seed}"
        total=0
        for row in panel:
            initial,prog=canonical_public(row)
            z=execute(model,initial,prog,decoder="wide")
            seen=read_trace(z["trace"],family=family,source_id=row["id"])
            cases.extend(seen);total+=len(seen)
            trace_rows+=len(z["trace"]);models+=z["model_calls"];stop[z["status"]]+=1
        provenance.append(dict(role=role,seed=seed,checkpoint_sha256=digest,fixture_sha256=fixture_sha,
                               input_rows=len(panel),trace_rows=trace_rows,model_calls=models,
                               decoder_receipts=total,statuses=stop))
    return cases,provenance


def run(a):
    started_cpu, started_wall = process_time(), perf_counter()
    import torch
    from neural_ordinal_bounded_decode import decode_bounded, decode_grid
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    rows=adversaries(decode_grid)
    provenance=[]
    if a.weight:
        if a.fixture is None or not a.fixture_sha:
            raise ValueError("learned receipts require a SHA-sealed fixture")
        cases,provenance=collect_learned(a.weight,a.fixture,a.fixture_sha)
        rows.extend(cases)
    if a.receipt:
        for spec in a.receipt:
            family,digest,p=spec.split(":",2)
            data=json.loads(sealed(Path(p),digest))
            group=[]
            if isinstance(data,dict) and "learned_receipts" in data:
                for r in data["learned_receipts"]:
                    require_case(r)
                    group.append(r)
            else:
                trace_list=data["rows"] if isinstance(data,dict) else data
                for z in trace_list:
                    group.extend(read_trace(z["trace"],family="learned:"+family,source_id=z.get("id")))
            rows.extend(group);provenance.append(dict(receipt_sha256=digest,receipt_rows=len(group),family=family))
    out=check_pair(decode_grid,decode_bounded,rows,repeats=a.repeats)
    learned=[r for r in rows if r["family"].startswith("learned:")]
    fingerprint=sha256(json.dumps(learned,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    out.update(cpu_seconds=process_time()-started_cpu, wall_seconds=perf_counter()-started_wall, provenance=provenance,learned_receipts=learned,learned_receipts_sha256=fingerprint,
               mode="decoder decision only, widths fixed at 31",timing_note="paired warmed batch loops alternate comparator order. Ranking/training excluded.")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=None
    try:
        with NamedTemporaryFile(mode="w",encoding="utf8",dir=a.out.parent,delete=False) as f:
            tmp=Path(f.name);json.dump(out,f,indent=2,allow_nan=False);f.write("\n")
            f.flush();os.fsync(f.fileno())
        os.link(tmp,a.out)
    finally:
        if tmp is not None:tmp.unlink(missing_ok=True)
    print(json.dumps(dict(gate_exact_decision=out["gate_exact_decision"],results=out["results"])))


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path)
    p.add_argument("--fixture-sha")
    p.add_argument("--weight","--weights",action="append",metavar="ROLE:SEED:SHA:PATH")
    p.add_argument("--receipt",action="append",metavar="FAMILY:SHA:PATH")
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
