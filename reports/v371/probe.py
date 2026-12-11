"""Bounded normal-process lifetime probe; no external writes or resource load."""
import datetime as d, hashlib, json, os, resource, signal, time
from pathlib import Path
DURATION=330.0
CADENCE=15.0
start=time.monotonic_ns()
boot=hashlib.sha256(Path('/proc/sys/kernel/random/boot_id').read_bytes()).hexdigest()
code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
def log(kind,seq=None,signum=None):
    usage=resource.getrusage(resource.RUSAGE_SELF)
    now=time.time_ns()
    body={'event':kind,'seq':seq,'utc':d.datetime.fromtimestamp(now/1e9,d.timezone.utc).isoformat(),'wall_ns':now,'mono_ns':time.monotonic_ns(),'pid':os.getpid(),'ppid':os.getppid(),'boot_hash':boot,'code_sha256':code,'user_seconds':usage.ru_utime,'system_seconds':usage.ru_stime}
    if signum is not None:body['signal']=signum
    f.write(json.dumps(body,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
def stop(sig,frame):
    log('signal',signum=sig)
    raise SystemExit(128+sig)
with open('events.jsonl','x',encoding='utf-8') as f:
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):
        signal.signal(sig,stop)
    log('start')
    for i in range(1,int(DURATION/CADENCE)+1):
        target=start+round(i*CADENCE*1e9)
        while time.monotonic_ns()<target:
            time.sleep((target-time.monotonic_ns())/1e9 if target>time.monotonic_ns() else 0)
        log('tick',i)
    log('complete')
