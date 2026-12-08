"""Run identical VM-Math CPU work at several concurrency levels."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

TASKS=("architecture","training","data","independent")


def samples(active):
    target=set(active)
    result={}
    for row in Path("/proc").iterdir():
        if not row.name.isdigit():
            continue
        try:
            fields=(row/"stat").read_text().rsplit(")",1)[1].split()
            group=int(fields[2])
            if group in target:
                result[group]=result.get(group,0)+int(fields[21])*os.sysconf("SC_PAGE_SIZE")
        except (OSError,ValueError,IndexError):
            pass
    return result


def canonical(obj):
    if isinstance(obj,dict):
        # Scores / hashes are compared separately from measurement or paths.
        return {k:canonical(v) for k,v in obj.items() if not re.search(
            r"(^resources$|elapsed|wall|(^|_)cpu($|_)|rss|(^|_)seconds($|_)|duration|time_ms|(^|_)threads($|_)|output_dir|^started_at$|^finished_at$)",k,re.I)}
    if isinstance(obj,list):
        return [canonical(v) for v in obj]
    return obj


def quality(out):
    opts=[out/x for x in ("summary.json","result.json","metrics.json") if (out/x).exists()]
    if not opts:
        raise ValueError("workload did not emit structured results: "+out.name)
    raw=json.loads(opts[0].read_text())
    return canonical(raw.get("quality",raw)),opts[0].name


def total_cpu():
    text=Path("/sys/fs/cgroup/cpuacct/cpuacct.usage")
    try:return int(text.read_text())/1e9
    except OSError:return None


def one(root,out,limit,trial,order):
    waiting=list(order)
    active={}
    out.mkdir(parents=True,exist_ok=False)
    baseline_cpu=total_cpu()
    when=time.monotonic()
    peak=0
    high_active=0
    result={}
    requested_threads={"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1"}
    while waiting or active:
        while waiting and len(active)<limit:
            key=waiting.pop(0)
            place=out/key
            place.mkdir()
            f=(place/"stdout.log").open("wb")
            err=(place/"stderr.log").open("wb")
            t=time.monotonic()
            child=subprocess.Popen(["bash",str(root/key/"run.sh"),str(place)],
                  cwd=root/key,env={**os.environ,**requested_threads},stdout=f,stderr=err,start_new_session=True)
            active[child.pid]=(child,t,key,place,f,err)
            high_active=max(high_active,len(active))
        peak=max(peak,sum(samples(active).values()))
        for pid,record in list(active.items()):
            runner,t,key,place,stdout,stderr=record
            if time.monotonic()-t>210:
                os.killpg(pid,signal.SIGTERM)
                time.sleep(.15)
                try:os.killpg(pid,signal.SIGKILL)
                except ProcessLookupError:pass
            code,status,ru=os.wait4(pid,os.WNOHANG)
            if not code:
                continue
            runner.returncode=os.waitstatus_to_exitcode(status)
            stdout.close()
            stderr.close()
            if runner.returncode:
                raise RuntimeError(f"{key} exited {runner.returncode}: "+(place/"stderr.log").read_text()[-700:])
            clean,filename=quality(place)
            raw=json.dumps(clean,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
            result[key]=dict(start_offset_s=t-when,wall_s=time.monotonic()-t,
                             user_s=ru.ru_utime,system_s=ru.ru_stime,max_rss_mib=ru.ru_maxrss/1024,
                             summary=filename,quality_sha256=sha256(raw).hexdigest(),quality=clean)
            del active[pid]
        if active:
            time.sleep(.12)
    finish_cpu=total_cpu()
    return dict(trial=trial,requested_jobs=limit,peak_live_jobs=high_active,wall_s=time.monotonic()-when,
       sampled_sum_rss_mib=peak/1024**2,workers_cpu_s=sum(x["user_s"]+x["system_s"] for x in result.values()),
       cgroup_cpu_delta_s=finish_cpu-baseline_cpu if baseline_cpu is not None and finish_cpu is not None else None,
       workloads=result,order=order)


def run(root,out,modes,start_order=None):
    out.mkdir(parents=True,exist_ok=True)
    if (out/"trials.json").exists():
        raise FileExistsError(out/"trials.json")
    aff=os.sched_getaffinity(0)
    mem=int(re.search(r"^MemTotal:\s+(\d+)",Path("/proc/meminfo").read_text(),re.M)[1])
    cp=Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
    period=Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
    info={"affinity_logical_cpus":len(aff),"vm_ram_mib":mem/1024,
          "cpu_quota_v1_us":int(cp.read_text()) if cp.exists() else None,
          "cpu_period_v1_us":int(period.read_text()) if period.exists() else None,
          "rss_note":"sampled process-group RSS sum may double-count shared mappings; not host memory"}
    records=[]
    stable=None
    for j,mode in enumerate(modes):
        order=list(start_order if start_order is not None else (TASKS if j%2==0 else reversed(TASKS)))
        data=one(root,out/f"trial-{j+1}-jobs-{mode}",mode,j+1,order)
        sig={k:v["quality_sha256"] for k,v in data["workloads"].items()}
        if stable is None:
            stable=sig
        data["quality_reproduced"]={k:v==stable[k] for k,v in sig.items()}
        records.append(data)
        p=out/"trials.tmp"
        p.write_text(json.dumps(dict(environment=info,trials=records),indent=2,allow_nan=False)+"\n")
        os.replace(p,out/"trials.json")
        print(json.dumps({k:v for k,v in data.items() if k not in ("workloads",)}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--modes",type=int,nargs="+",default=[1,4,2])
    p.add_argument("--longest-first-from",type=Path)
    a=p.parse_args()
    if not a.modes or any(n not in (1,2,4) for n in a.modes):
        p.error("use measured concurrency 1, 2 or 4")
    order=None
    if a.longest_first_from:
        baseline=json.loads(a.longest_first_from.read_text())["trials"][0]
        if baseline["requested_jobs"]!=1:
            p.error("compute job order from the serial baseline")
        order=sorted(TASKS,key=lambda k:-baseline["workloads"][k]["wall_s"])
    run(a.root.resolve(),a.out.resolve(),a.modes,order)
