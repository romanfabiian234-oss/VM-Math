"""Frozen matched CPU-time / analytic-work comparison for V338."""
import argparse,hashlib,json,statistics,time
from pathlib import Path
import audit_pvs_math_interval_v338 as p
import audit_flyspeck_elementary_box_v336 as e

def audit(path):
    data=path.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()!=p.SHA:raise ValueError("bad source")
    roots=[(box,p.reduce_abs(g)[0]) for _,box,g in p.get_roots(data.decode())]
    out=[]
    for j in range(9):
        obs={}
        for mode in (("direct","centered") if j%2==0 else ("centered","direct")):
            # Independent runs, no inherited point-value cache for either arm.
            e.exp0.cache_clear();e.log0.cache_clear();e.trig0.cache_clear()
            t=time.process_time_ns()
            work=verified=0
            for box,gs in roots:
                result=[p.prove(x,box,mode) for x in gs]
                work+=sum(n for _,n in result);verified+=all(k for k,_ in result)
            ms=(time.process_time_ns()-t)/1e6
            assert verified==7
            obs[mode]={"cpu_ms":round(ms,6),"cells":work,
                "elementary_cache_misses":e.exp0.cache_info().misses+e.log0.cache_info().misses,
                "verified":verified}
        out.append(obs)
    med={m:{k:statistics.median(s[m][k] for s in out) for k in out[0][m]} for m in ("direct","centered")}
    return dict(git_blob=p.SHA,roots=len(roots),paired_repetitions=len(out),trials=out,medians=med,
       centered_cpu_ratio=med["centered"]["cpu_ms"]/med["direct"]["cpu_ms"],fit_admitted=False)
if __name__=="__main__":
    p0=argparse.ArgumentParser();p0.add_argument("--source",type=Path,required=True)
    p0.add_argument("--out",type=Path,required=True);p0.add_argument("--threads",type=int,required=True)
    a=p0.parse_args();assert a.threads==1
    a.out.write_text(json.dumps(audit(a.source),indent=2,sort_keys=True)+"\n")
