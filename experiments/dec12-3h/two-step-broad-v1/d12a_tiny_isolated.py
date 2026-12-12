"""Public benchmark, Python stdlib only. Prompt timing excludes labels."""
import time
START=time.perf_counter()
import sys,argparse,hashlib,json,statistics
from fractions import Fraction
from pathlib import Path
from d12a_tiny_cpu import Tiny

def run(archive,digest,test):
    buf=test.read_bytes()
    if hashlib.sha256(buf).hexdigest()!='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14':
        raise ValueError('unexpected test file')
    lines=buf.splitlines()
    texts=[json.loads(x)['question'] for x in lines]
    t=time.perf_counter_ns()
    with archive.open('rb') as f:payload=f.read(14000)
    engine=Tiny(payload,digest)
    build=time.perf_counter_ns()-t
    guessed=[];cpu=[];wall=[];skip=[]
    for x in texts:
        t=time.perf_counter_ns();c=time.process_time_ns()
        result=engine.predict(x)
        hc=time.process_time_ns()-c;ht=time.perf_counter_ns()-t
        guessed.append(result.get('checked_integer_answer'))
        if result['status']=='abstain':skip.append(ht)
        else:cpu.append(hc);wall.append(ht)
    answers=[Fraction(json.loads(x)['answer'].rsplit('####',1)[1].strip().replace(',','')) for x in lines]
    def metrics(x):
        z=sorted(v*1e-6 for v in x)
        return dict(n=len(x),median=statistics.median(z),p95=z[int((len(z)-1)*.95)],p99=z[int((len(z)-1)*.99)],maximum=max(z),sum_ms=sum(z))
    if any(k in sys.modules for k in ('torch','numpy','scipy')):raise RuntimeError('unexpected numerical package')
    try:
        import resource
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except ImportError:rss=None
    return dict(route='tiny_standalone_raw_signed',trial_s=time.perf_counter()-START,total=len(answers),answered=len(wall),
       correct=sum(p==y for p,y in zip(guessed,answers,strict=True)),bytes=len(payload),digest=digest,peak_rss_platform_units=rss,
       stdlib_only=True,wall_ms=metrics(wall),cpu_ms=metrics(cpu),refusal_wall_ms=metrics(skip),
       load_archive_ms=build*1e-6,note='All raw rows. Strict plain-prose guard, signed integer path. Linux peak RSS in KiB (macOS bytes). Times include parsing, feature extraction, scoring and exact arithmetic. Wall timings over admitted cases separately from abstentions. Only a measured run, no general speed claim.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True);p.add_argument('--digest',required=True);p.add_argument('--test',type=Path,required=True)
    p.add_argument('--threads',type=int,default=1);p.add_argument('--out',type=Path)
    a=p.parse_args();summary=run(a.archive,a.digest,a.test)
    text=json.dumps(summary,sort_keys=True)
    if a.out:
        with a.out.open('x') as f:f.write(text+'\n')
    else:print(text)
