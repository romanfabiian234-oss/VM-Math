"""Persistent single-owner CPU queue for local VM-Math experiments.

A declared thread limit is enforced through the child's CLI/environment.
RSS is observed, not hard-limited by this tool; reserve enough headroom.
"""
import argparse
from datetime import datetime
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import shutil
from statistics import median
import subprocess
import sys
import time

from research_inbox import packets,ready_files,validate_job_budget


def checksum(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def atomic(path,data):
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("w") as f:
        json.dump(data,f,indent=2,sort_keys=True,allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def lockfile(path):
    fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def lease_is_held(path):
    """Observe a lease without creating a lock or relying on a stale PID."""
    try:
        with path.open("rb") as f:
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
    except FileNotFoundError:
        return False


def inspect(storage):
    current=storage/"queue.json"
    data=read(current) if current.exists() else {}
    # A last-known "running" record alone is not live process evidence.
    live=[]; stale=[]
    for k,v in data.items():
        if v["status"]!="running":
            continue
        row=dict(job=k,pid=v.get("pid"),threads=v.get("threads"),
                 started_unix=v.get("started_unix"))
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,54}",k):
            raise ValueError("invalid job ID in journal")
        (live if lease_is_held(storage/(k+".lock")) else stale).append(row)
    return dict(observed_unix=time.time(),coordinator_lease=lease_is_held(storage/"owner.lock"),
                live_jobs=live,recorded_running_without_lease=stale,
                counts={k:sum(v["status"]==k for v in data.values())
                        for k in ("pending","running","complete","failed","skipped")})


def deadline_policy(storage):
    path=storage/"deadline.json"
    if not path.exists():
        return None
    cfg=read(path)
    if set(cfg)!={"finish_by","report_reserve_seconds"}:
        raise ValueError("invalid experiment deadline record")
    end=datetime.fromisoformat(cfg["finish_by"])
    reserve=cfg["report_reserve_seconds"]
    if end.tzinfo is None or type(reserve) is not int or not 30<=reserve<=900:
        raise ValueError("use a timezone-aware deadline and reporting reserve")
    return end.timestamp(),reserve


def fits_deadline(job,policy,now):
    return policy is None or now+job["timeout"]+policy[1]<=policy[0]


def available_memory():
    p=Path("/proc/meminfo").read_text()
    return int(re.search(r"^MemAvailable:\s+(\d+)",p,re.M)[1])//1024


def child_rss(pid):
    try:
        stat=(Path("/proc")/str(pid)/"status").read_text()
        return int(re.search(r"^VmRSS:\s+(\d+)",stat,re.M)[1])//1024
    except (OSError,TypeError):
        return 0


def plan(ready,active,cpu,ram,cap,reserve):
    """Return one MRU-free dispatch decision from the current snapshot."""
    if not 1<=cap<=2:
        raise ValueError("hard process cap is two")
    if len(active)>=cap:
        return None
    free=cpu-sum(j["threads"] for j in active)
    left=ram-reserve-sum(max(0,j["ram"]-j.get("rss",0)) for j in active)
    fair=max(1,cpu//cap)
    for job in sorted(ready,key=lambda q:(-q.get("priority",0),-q["seconds"],q["id"])):
        if job["ram"]<=left and free>=1:
            return job,min(free,fair,job["max_threads"])
    return None



def measured_cap(maximum,evidence):
    """Reconsider 1 vs 2 only from repeated, identical-quality trials."""
    if maximum==1 or evidence is None:
        return maximum
    one=evidence.get("ordinary",evidence).get("trials",[])
    two=evidence.get("longest_first",evidence).get("trials",[])
    groups=[[r for r in one if r.get("requested_jobs")==1],
            [r for r in two if r.get("requested_jobs")==2]]
    if any(len(g)<2 for g in groups):
        return maximum
    def signatures(row):
        return {k:x["quality_sha256"] for k,x in row["workloads"].items()}
    expected=signatures(groups[0][0])
    if not expected or any(signatures(r)!=expected or not r["wall_s"]>0 for g in groups for r in g):
        return maximum
    serial,parallel=(median(r["wall_s"] for r in g) for g in groups)
    # A tie need not spend the extra resident memory on two jobs.
    return 2 if parallel<=.95*serial else 1


def clean_jobs(spec):
    jobs={}
    for raw in spec["jobs"]:
        j=dict(raw)
        key=j["id"]
        script=j["script"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,54}",key) or key in jobs:
            raise ValueError("invalid or duplicate job ID")
        if not re.fullmatch(r"[a-z0-9_]+\.py",script) or not Path(script).is_file():
            raise ValueError("queue accepts only a selected local Python file")
        args=j["args"]
        if not isinstance(args,list) or not all(isinstance(v,str) for v in args) or any(
            x=="--threads" or x.startswith("--threads=") for x in args):
            raise ValueError("thread counts belong to the dispatcher")
        validate_job_budget(j)
        if not isinstance(j.get("expected"),str) or not j.get("keys"):
            raise ValueError("a job must have a structured result")
        j.setdefault("needs",[])
        j.setdefault("stdout_json",False)
        jobs[key]=j
    for j in jobs.values():
        if j["id"] in j["needs"] or any(x not in jobs for x in j["needs"]):
            raise ValueError("invalid dependencies")
        condition=j.get("when")
        if condition is not None:
            if (not isinstance(condition,dict) or set(condition)!={"job","field","equals"}
                    or not all(isinstance(v,str) and 0<len(v)<=96 for v in condition.values())
                    or condition["job"] not in j["needs"]
                    or condition["field"] not in jobs[condition["job"]]["keys"]):
                raise ValueError("outcome gate must read a declared key from a direct prerequisite")
    visited=set()
    def visit(x,trail):
        if x in trail:
            raise ValueError("dependency cycle")
        if x in visited:
            return
        for p in jobs[x]["needs"]:
            visit(p,trail|{x})
        visited.add(x)
    for k in jobs:
        visit(k,set())
    return jobs


def valid(path,keys):
    try:
        data=read(path)
        return isinstance(data,dict) and all(k in data for k in keys)
    except (OSError,ValueError):
        return False


def resumable_artifact(job):
    path=job.get("resume_path")
    if not isinstance(path,str) or not path:
        return False
    try:
        artifact=Path(path)
        return artifact.is_file() and artifact.stat().st_size>0
    except OSError:
        return False


def run(a):
    if a.reserve_mib<512:
        raise ValueError("keep working memory headroom")
    storage=a.state.absolute()
    storage.mkdir(parents=True,exist_ok=True)
    global_dir=Path.cwd()/".vm-compute-locks"
    global_dir.mkdir(exist_ok=True)
    owner=lockfile(global_dir/"owner.lock")
    if owner is None:
        print(json.dumps(dict(status="already_running")),flush=True)
        return
    lease=lockfile(storage/"owner.lock")
    if lease is None:
        os.close(owner)
        print(json.dumps(dict(status="already_running")),flush=True)
        return
    try:
        run_locked(a,storage,global_dir)
    finally:
        os.close(lease)
        os.close(owner)


def available_disk_mib(storage):
    return min(shutil.disk_usage(p).free//2**20 for p in (storage, Path.cwd()))


def manifest_signature(path):
    stat=path.stat()
    return (stat.st_ino,stat.st_mtime_ns,stat.st_size)


def run_locked(a,storage,global_dir):
    disk_reserve=getattr(a,'disk_reserve_mib',192)
    if disk_reserve<128:
        raise ValueError('keep checkpoint disk headroom')
    free=available_disk_mib(storage)
    if free<disk_reserve:
        now=time.time()
        idle=storage/"last-idle.json"
        previous=read(idle) if idle.exists() else {}
        record=dict(reason="disk_reserve",since=previous.get("since",now),observed_unix=now)
        # A failed metadata write on a truly full disk must not admit work.
        try:
            atomic(idle,record)
        except OSError:
            pass
        print(json.dumps(dict(event='waiting_to_resume',reason='disk_reserve',time_unix=now,
                              free_mib=free,disk_reserve_mib=disk_reserve)),flush=True)
        return
    inbox=getattr(a,"inbox",None)
    def generation():
        return (manifest_signature(a.manifest),
                tuple((p.name,manifest_signature(p)) for p in ready_files(inbox)))
    stamp=generation()
    frontier=getattr(a,"frontier",None)
    registry_file=storage/"frontier.json"
    registry=read(registry_file) if registry_file.exists() else []
    allowlist=getattr(a,"allowlist",None)
    def approved(job):
        if allowlist is not None:
            known=read(allowlist)
            name=job["script"]
            if known.get(name)!=hashlib.sha256(Path(name).read_bytes()).hexdigest():
                raise ValueError("queue script is not in the exact local allowlist")
    def combined(base, decisions):
        staged=[j for p in packets(inbox) for j in p["jobs"]]
        out=clean_jobs({"jobs":read(base)["jobs"]+staged+[j for d in decisions for j in d["jobs"]]})
        for job in out.values():
            approved(job)
        return out
    jobs=combined(a.manifest,registry)
    origins={j["id"]:(p["id"],p.get("ready_unix")) for p in packets(inbox) for j in p["jobs"]}
    policy=deadline_policy(storage)
    current=storage/"queue.json"
    data=read(current) if current.exists() else {}
    if not set(data)<=set(jobs):
        raise ValueError("do not remove queued job history")
    for key,j in jobs.items():
        state=data.setdefault(key,dict(spec=checksum(j),status="pending",attempts=0))
        if state["spec"]!=checksum(j):
            raise ValueError("do not modify existing job definitions; use a new ID")
    atomic(current,data)
    begin=time.monotonic()
    cap=measured_cap(a.max_heavy,read(a.evidence) if a.evidence else None)
    cpu=max(1,len(os.sched_getaffinity(0))-1)
    runners={}
    blocked_since=None
    frontier_status={}
    last_stop=storage/"last-idle.json"
    state_clock=read(last_stop) if last_stop.exists() else {}
    last_observed_finish=max((v.get("finished_unix") or 0 for v in data.values()),default=0)

    def emit(event,**fields):
        moment=time.time()
        if event=="waiting_to_resume":
            atomic(last_stop,dict(reason=fields.get("reason"),since=last_observed_finish or moment,
                                  observed_unix=moment,remaining=fields.get("pending"),
                                  frontier_counts=fields.get("frontier_counts")))
        print(json.dumps(dict(event=event,time_unix=moment,**fields)),flush=True)

    def mark_unrecoverable(key,reason):
        state=data[key]
        state.update(status="failed",exit=None,reconciled_unix=time.time(),
                     failure_reason=reason)
        emit("interruption_unrecoverable",job=key,reason=reason,exit=None)
        atomic(current,data)

    def finish(key,success,rc=None):
        nonlocal last_observed_finish
        j=jobs[key]
        state=data[key]
        out=Path(j["expected"])
        captured=Path(state.get("log","__missing_stdout__"))
        if success and j["stdout_json"] and valid(captured,j["keys"]):
            out.parent.mkdir(parents=True,exist_ok=True)
            atomic(out,read(captured))
        if rc is not None:
            last_observed_finish=time.time()
        if success and valid(out,j["keys"]):
            state.update(status="complete",exit=rc)
            if rc is None:
                state["reconciled_unix"]=time.time()
                emit("complete_recovered_receipt",job=key,threads=state.get("threads"))
            else:
                state["finished_unix"]=last_observed_finish
                emit("complete",job=key,peak_rss_mib=state.get("peak_rss_mib",0),threads=state.get("threads"))
        elif rc is None and state["attempts"]<2 and resumable_artifact(j):
            state.update(status="pending",interrupted=True)
            emit("available_after_interruption",job=key)
        elif rc is None:
            mark_unrecoverable(key,"resume_attempt_limit" if state["attempts"]>=2
                               else "no_verified_receipt_or_resumable_artifact")
            return
        else:
            state.update(status="failed",exit=rc,finished_unix=last_observed_finish)
            emit("failed",job=key,exit=rc)
        atomic(current,data)

    def outcome(j):
        condition=j.get("when")
        if condition is None:
            return True
        try:
            value=read(Path(jobs[condition["job"]]["expected"]))[condition["field"]]
        except (OSError,ValueError,KeyError,TypeError):
            return None
        return value==condition["equals"] if isinstance(value,str) else None

    def prune():
        # Propagate a known negative decision, never assume a malformed
        # receipt is equivalent to an explicit rejection.
        changed=True
        while changed:
            changed=False
            for key,j in jobs.items():
                state=data[key]
                if state["status"]!="pending":
                    continue
                statuses=[data[k]["status"] for k in j["needs"]]
                if "failed" in statuses:
                    reason="upstream_failed"
                elif "skipped" in statuses:
                    reason="upstream_branch_skipped"
                elif all(x=="complete" for x in statuses) and outcome(j) is False:
                    reason="outcome_not_selected"
                else:
                    continue
                state.update(status="skipped",skip_reason=reason,finished_unix=time.time())
                changed=True
                atomic(current,data)
                emit("skipped",job=key,reason=reason)

    emit("policy",max_heavy=cap,logical_cpu_budget=cpu,reserve_mib=a.reserve_mib,disk_reserve_mib=disk_reserve)
    while True:
        try:
            latest=generation()
        except OSError:
            latest=None
        if latest!=stamp:
            stamp=latest
            try:
                if latest is None:
                    raise ValueError("manifest is unavailable")
                amended=combined(a.manifest,registry)
                if not set(jobs)<=set(amended) or any(checksum(amended[k])!=x["spec"] for k,x in data.items()):
                    raise ValueError("queue already running; only append work with new IDs")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                # Preserve active wrappers and the last valid schedule. A new
                # manifest generation can recover without interrupting either.
                emit("queue_reload_rejected",error_type=type(exc).__name__,jobs=len(jobs))
            else:
                for key,j in amended.items():
                    data.setdefault(key,dict(spec=checksum(j),status="pending",attempts=0))
                jobs=amended
                origins={j["id"]:(p["id"],p.get("ready_unix")) for p in packets(inbox) for j in p["jobs"]}
                atomic(current,data)
                emit("queue_appended",jobs=len(jobs))
        active=[]
        for key,j in jobs.items():
            state=data[key]
            if key in runners:
                p,opened,started=runners[key]
                rss=child_rss(p.pid)
                state["peak_rss_mib"]=max(rss,state.get("peak_rss_mib",0))
                over_rss=getattr(a,"enforce_rss",False) and rss>j["ram"]
                if (time.monotonic()-started>j["timeout"] or over_rss) and p.poll() is None:
                    emit("job_budget_stop",job=key,reason="rss" if over_rss else "timeout")
                    try:
                        os.killpg(p.pid,signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                rc=p.poll()
                if rc is not None:
                    for f in opened:
                        f.close()
                    del runners[key]
                    state["wall_s"]=time.monotonic()-started
                    finish(key,rc==0,rc)
                    continue
                active.append(dict(threads=state["threads"],ram=j["ram"],rss=rss))
                continue
            if state["status"] not in ("pending","running"):
                continue
            gate=lockfile(storage/(key+".lock"))
            if gate is None: # child may outlive a previous coordinator
                active.append(dict(threads=state.get("threads",j["max_threads"]),ram=j["ram"],
                                   rss=child_rss(state.get("pid",0))))
                state["status"]="running"
                continue
            os.close(gate)
            if state["status"]=="running":
                finish(key,True,rc=None)

        prune()
        if frontier and time.monotonic()-begin<a.start_window_s:
            from research_frontier import admit
            try:
                frontier_status={}
                added=admit(read(frontier),registry,data,jobs,read,checksum,dispositions=frontier_status)
                if added:
                    proposed=combined(a.manifest,registry+added)
                    if any(k not in proposed or checksum(proposed[k])!=v["spec"] for k,v in data.items()):
                        raise ValueError("existing queue changed while planning")
                    atomic(registry_file,registry+added)
                    registry+=added
                    for k,j in proposed.items():
                        data.setdefault(k,dict(spec=checksum(j),status="pending",attempts=0))
                    jobs=proposed
                    atomic(current,data)
                    for d in added:
                        emit("series_admitted",series=d["series"],evidence=d["evidence"],
                             added=[j["id"] for j in d["jobs"]])
            except (OSError,ValueError,KeyError,TypeError) as exc:
                emit("planning_blocked",reason=type(exc).__name__)
                frontier=None  # do not flood the journal or interrupt active jobs
        while time.monotonic()-begin<a.start_window_s:
            if available_disk_mib(storage)<disk_reserve:
                break
            ready=[]
            for k,j in jobs.items():
                if (data[k]["status"]!="pending" or not all(data[q]["status"]=="complete" for q in j["needs"])
                        or outcome(j) is not True or not fits_deadline(j,policy,time.time())):
                    continue
                observed=[v["wall_s"] for m,v in data.items()
                          if v["status"]=="complete" and "wall_s" in v
                          and jobs[m]["script"]==j["script"]
                          and .8<=jobs[m]["seconds"]/j["seconds"]<=1.25
                          and .5<=v["wall_s"]/j["seconds"]<=2.]
                ready.append(dict(j,seconds=median(observed)) if observed else j)
            m=available_memory()
            picked=plan(ready,active,cpu,m,cap,a.reserve_mib)
            if not picked:
                break
            j,n=picked
            approved(j)
            key=j["id"]
            lease=lockfile(storage/(key+".lock"))
            if lease is None:
                break
            slot=next((fd for index in range(2)
                       if (fd:=lockfile(global_dir/(f"slot-{index}.lock"))) is not None),None)
            if slot is None:
                os.close(lease)
                break
            state=data[key]
            if state.get("interrupted") and not resumable_artifact(j):
                os.close(slot); os.close(lease)
                mark_unrecoverable(key,"resume_artifact_missing_before_launch")
                prune()
                continue
            state["attempts"]+=1
            path=storage/f'{key}.{state["attempts"]}.stdout'
            stderr=storage/f'{key}.{state["attempts"]}.stderr'
            f,g=path.open("wb"),stderr.open("wb")
            cmd=[sys.executable,j["script"],*j["args"],"--threads",str(n)]
            if state.get("interrupted"):
                cmd.append("--resume")
            env={**os.environ,"OMP_NUM_THREADS":str(n),"OPENBLAS_NUM_THREADS":"1",
                 "MKL_NUM_THREADS":str(n),"NUMEXPR_NUM_THREADS":"1","PYTHONUNBUFFERED":"1"}
            try:
                # A separate process group gives timeout a bounded kill scope.
                # In ordinary mode the child remains in the same POSIX session.
                launch={"process_group":0} if getattr(a,"ordinary_group",False) else {"start_new_session":True}
                p=subprocess.Popen(cmd,stdout=f,stderr=g,env=env,pass_fds=(lease,slot),**launch)
            except Exception:
                f.close();g.close()
                raise
            finally:
                os.close(slot)
                os.close(lease)
            runners[key]=(p,(f,g),time.monotonic())
            state.update(status="running",pid=p.pid,threads=n,log=str(path),stderr=str(stderr),
                         started_unix=time.time())
            active.append(dict(threads=n,ram=j["ram"],rss=0))
            atomic(current,data)
            extra={}
            if key in origins:
                proposal,ready=origins[key]
                extra["ready_proposal"]=proposal
                if type(ready) in (int,float):
                    extra["ready_to_start_s"]=max(0.,state["started_unix"]-ready)
            if len(active)==1 and last_observed_finish:
                extra["observed_idle_s"]=max(0.,state["started_unix"]-last_observed_finish)
                if state_clock:
                    extra["previous_stop_reason"]=state_clock.pop("reason",None)
                    state_clock.clear()
                    last_stop.unlink(missing_ok=True)
            emit("start",job=key,threads=n,mem_available_mib=m,heavy=len(active),**extra)

        pending=[k for k,v in data.items() if v["status"]=="pending"]
        if not active:
            if not pending or time.monotonic()-begin>=a.start_window_s:
                counts=Counter(frontier_status.values())
                emit("waiting_to_resume",pending=len(pending),frontier_counts=dict(counts),
                     reason=("session_window" if time.monotonic()-begin>=a.start_window_s
                             else "planning_receipt_unavailable" if counts["receipt_unavailable"]
                             else "research_frontier_exhausted" if frontier else "queue_drained"))
                break
            free=available_disk_mib(storage)
            if free<disk_reserve:
                emit('waiting_to_resume',pending=len(pending),reason='disk_reserve',free_mib=free,disk_reserve_mib=disk_reserve)
                break
            dependencies_clear=[k for k in pending if all(data[x]["status"]=="complete" for x in jobs[k]["needs"])]
            admitted=[k for k in dependencies_clear if outcome(jobs[k]) is True]
            if dependencies_clear and not admitted:
                emit("waiting_to_resume",pending=len(pending),reason="unverified_outcome_receipt")
                break
            ready=any(fits_deadline(jobs[k],policy,time.time()) for k in admitted)
            if admitted and not ready:
                emit("waiting_to_resume",pending=len(pending),reason="deadline_admission")
                break
            blocked_since=blocked_since or time.monotonic()
            if not ready or time.monotonic()-blocked_since>8:
                emit("waiting_to_resume",pending=len(pending),reason="dependencies" if not ready else "resource_reserve")
                break
        else:
            blocked_since=None
        time.sleep(.35)
    atomic(current,data)
    emit("leave",counts={k:sum(x["status"]==k for x in data.values())
                         for k in ("pending","running","complete","failed","skipped")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path,nargs="?")
    p.add_argument("--state",type=Path,required=True)
    p.add_argument("--evidence",type=Path)
    p.add_argument("--frontier",type=Path)
    p.add_argument("--inbox",type=Path)
    p.add_argument("--max-heavy",type=int,choices=(1,2),default=2)
    p.add_argument("--start-window-s",type=float,default=600.)
    p.add_argument("--reserve-mib",type=int,default=1536)
    p.add_argument("--disk-reserve-mib",type=int,default=192)
    p.add_argument("--inspect",action="store_true")
    p.add_argument("--ordinary-group",action="store_true")
    p.add_argument("--enforce-rss",action="store_true")
    p.add_argument("--allowlist",type=Path)
    a=p.parse_args()
    if a.inspect:
        print(json.dumps(inspect(a.state),sort_keys=True))
    elif a.manifest is None:
        p.error("manifest is required to dispatch")
    else:
        run(a)
