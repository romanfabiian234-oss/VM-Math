"""Replay precomputed bounded DAG schedules through the frozen learned ALU."""

import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import re
import resource
from time import perf_counter, process_time

import numpy as np
import torch

from audit_adaptive_rational_input import load_stack
from audit_neural_dag_register_headroom import MAX_ROWS, load_case
from train_polynomial_pointer_compiler import Arithmetic, WIDTH


FIXTURE_CAP=256*1024
REPORT_CAP=2*1024*1024
ACTION_CAP=192
MODES=("optimum","greedy","lookahead")
OP={"+":0,"-":1,"*":2,"/":3,0:0,1:1,2:2,3:3}
FINAL=re.compile(r"-?[0-9]+(?:/[1-9][0-9]*)?")


def _read(path,cap):
    if path.stat().st_size>cap:
        raise ValueError("input archive exceeds bounds")
    raw=path.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def _validate_plan(row,mode):
    """Verify resource/lifetime ledger independent of learned arithmetic."""
    trace=mode["trace"]
    if (not isinstance(trace,list) or len(trace)>ACTION_CAP
            or type(mode["operations"]) is not int or len(trace)!=mode["operations"]):
        raise ValueError("schedule action count invalid")
    nodes={f"n{i}":x for i,x in enumerate(row["nodes"])}
    leaves={f"l{i}" for i in range(len(row["leaves"]))}
    live=set()
    visited=set()
    repeated=peak=evictions=0
    running=[]
    complete=(mode["status"]=="solved")
    if mode["status"] not in ("solved","infeasible","action_cap","state_cap","edge_cap","dead_end"):
        raise ValueError("unknown schedule status")
    for i,t in enumerate(trace):
        if not isinstance(t,dict) or not {"node"}<=set(t)<={"node","evict"}:
            raise ValueError("unexpected schedule action")
        key=t["node"]
        evict=t.get("evict")
        if not isinstance(key,str) or key not in nodes or key in live:
            raise ValueError("duplicate or unknown operation")
        op,one,two=nodes[key]
        if one not in leaves|live or two not in leaves|live:
            raise ValueError("read from a nonresident value")
        if evict is not None:
            if not isinstance(evict,str) or evict not in live:
                raise ValueError("invalid eviction")
            live.remove(evict)
            evictions+=1
        live.add(key)
        if len(live)>row["capacity"]:
            raise ValueError("certificate exceeded resident capacity")
        peak=max(peak,len(live))
        repeated+=int(key in visited)
        visited.add(key)
        if key==row["target"] and (not complete or i+1!=len(trace)):
            raise ValueError("trace continued after completion or claimed unsafe partial")
        running.append((key,evict,OP[op],one,two))
    if (row["target"] in live)!=complete:
        raise ValueError("schedule completion metadata disagrees")
    proof=mode["certificate"]
    if proof.get("valid") is not True or proof.get("peak")!=peak or proof.get("recomputations")!=repeated:
        raise ValueError("schedule certificate disagrees with independent replay")
    return running,dict(peak_resident=peak,recomputations=repeated,evictions=evictions)


def _literal(token):
    # Only input packing; all operations on these values are learned bit ALU.
    val=int(token)
    if abs(val).bit_length()>WIDTH:
        raise ValueError("literal outside learned register width")
    sign,mag,den=Arithmetic.literal(abs(val))
    return int(val<0),mag,den


def _decode(reg):
    # Audit-only conversion after the trace fully completes.
    sign,n,d=reg
    top,bot=(int("".join(str(int(x)) for x in q),2) for q in (n,d))
    if bot==0 or (sign and not top):
        raise ValueError("invalid learned target register")
    return Fraction(-top if sign else top,bot)


def replay(row, mode, backend, routes, leaves):
    ops,ledger=_validate_plan(row,mode)
    rec=dict(schedule_status=mode["status"],planned_operations=len(ops),**ledger,
             status="refused",reason=None,alu_calls=0,seconds=0.,actual_peak_resident=0)
    if mode["status"]!="solved":
        rec["reason"]="incomplete_schedule:"+mode["status"]
        return rec

    live={}
    alu=Arithmetic(backend,routes)
    begin=perf_counter()
    for i,(write,evict,op,left,right) in enumerate(ops):
        # Capture operands before evicting their storage slots. An ALU refusal
        # never mutates live values or emits any target/partial result.
        a=live[left] if left in live else leaves[left]
        b=live[right] if right in live else leaves[right]
        try:
            value=alu.dispatch(op,(a,),(b,))[0]
        except ValueError as err:
            rec.update(reason=f"learned_alu:{err}",failure_action=i,
                       alu_calls=alu.calls,seconds=perf_counter()-begin)
            return rec
        if evict is not None:
            del live[evict]
        live[write]=value
        rec["actual_peak_resident"]=max(rec["actual_peak_resident"],len(live))
    rec.update(alu_calls=alu.calls,seconds=perf_counter()-begin)
    if alu.calls!=len(ops) or rec["actual_peak_resident"]!=ledger["peak_resident"]:
        raise ValueError("learned replay differs from operation or storage ledger")
    target=_decode(live[row["target"]])
    if target!=Fraction(row["expected"]):
        rec.update(status="wrong",reason="sealed_expected_mismatch")
        return rec
    rec.update(status="exact",reason=None)
    return rec


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    fixture,seal=_read(a.fixture,FIXTURE_CAP)
    h,head_seal=_read(a.headroom,REPORT_CAP)
    if seal!=a.expect_sha or h.get("fixture_sha256")!=seal or h.get("schema")!="vm-neural-dag-register-headroom-v1":
        raise ValueError("fixture or headroom seal mismatch")
    rows=fixture["rows"]
    reports=h["results"]["rows"]
    if (not 1<=len(rows)<=MAX_ROWS or len(rows)!=len(reports)
            or len({r["id"] for r in rows})!=len(rows)):
        raise ValueError("replay inventory mismatch")
    _,backend,routes,*_=load_stack(a.stack,a.seed)
    summary={mode:Counter() for mode in MODES}
    details=[]
    for row,z in zip(rows,reports,strict=True):
        load_case(row)
        if (row["id"]!=z["id"] or row.get("pair",row["id"])!=z["pair"]
                or row["capacity"]!=z["capacity"] or len(row["nodes"])!=z["nodes"]
                or set(z["modes"])!=set(MODES) or not isinstance(row.get("expected"),str)
                or len(row["expected"])>128 or FINAL.fullmatch(row["expected"]) is None):
            raise ValueError("row provenance or expected target format mismatch")
        leaves={f"l{i}":_literal(v) for i,v in enumerate(row["leaves"])}
        entries={}
        for mode in MODES:
            q=replay(row,z["modes"][mode],backend,routes,leaves)
            entries[mode]=q
            natural=summary[mode]
            natural[q["status"]]+=1
            natural["planned_operations"]+=q["planned_operations"]
            natural["alu_calls"]+=q["alu_calls"]
            natural["runtime_seconds"]+=q["seconds"]
            natural["actual_peak_resident"]=max(natural["actual_peak_resident"],q["actual_peak_resident"])
            if q["status"]=="exact":
                natural["certified_alu_calls"]+=q["alu_calls"]
        details.append(dict(id=row["id"],capacity=row["capacity"],modes=entries))
    results=dict(total=len(rows),summary=summary,rows=details,
                 uncertified_outputs=sum(x["wrong"] for x in summary.values()))
    out=dict(config=dict(schema="vm-neural-dag-register-replay-v1",seed=a.seed,threads=a.threads,width=WIDTH,
                         exact_expected_offline=True,headroom_sha256=head_seal,fixture_sha256=seal),
             results=results,fixture_sha256=seal,cpu_seconds=process_time()-cpu,wall_seconds=perf_counter()-wall,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    dest=a.out if a.out.suffix==".json" else a.out/"result.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(dest)
    print(json.dumps(summary,sort_keys=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--headroom",type=Path,required=True)
    p.add_argument("--expect-sha",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"))
    run(p.parse_args())
