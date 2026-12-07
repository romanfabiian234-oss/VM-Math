"""Clock arithmetic with a separate benchmark-only chronological convention."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import resource
import time

from expression_eval import Unsupported

CLOCK=r"(?:1[0-2]|[1-9]):[0-5]\d (?:AM|PM)"
OFFSET=re.compile(r"What is (\d{1,4}) minute(?:s)? (before|after) ("+CLOCK+r")\?")
BETWEEN=re.compile(r"How many minutes are there between ("+CLOCK+r") and ("+CLOCK+r")( on the same day|, taking the second time as the next occurrence)?\?")


def minutes(clock):
    if not re.fullmatch(CLOCK,clock):
        raise Unsupported("clock_format")
    a,pm=clock.split()
    h,m=map(int,a.split(":"))
    return (h%12+12*(pm=="PM"))*60+m


def display(n):
    h,m=divmod(n%1440,60)
    return f"{h%12 or 12}:{m:02d} {'PM' if h>=12 else 'AM'}"


def solve(q,mode):
    if not isinstance(q,str) or len(q)>180:
        raise Unsupported("question_limit")
    m=OFFSET.fullmatch(q)
    if m:
        count,op,at=m.groups()
        delta=int(count)*(1 if op=="after" else -1)
        return display(minutes(at)+delta)
    m=BETWEEN.fullmatch(q)
    if not m:
        raise Unsupported("question_form")
    a,b,explicit=m.groups()
    a,b=minutes(a),minutes(b)
    if explicit==" on the same day":
        return abs(b-a)
    if explicit:
        return (b-a)%1440 if a!=b else 1440
    if mode=="abs":
        return abs(b-a)
    if mode=="benchmark_forward":
        return (b-a)%1440
    raise Unsupported("ambiguous_day_order")


def panel(seed,n):
    from mathematics_dataset.modules import measurement
    random.seed(seed)
    mk=measurement.test()["time"]
    rows=[]
    for _ in range(n):
        p=mk()
        rows.append((str(p.question),str(p.answer)))
    return rows,hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()


def audit():
    now=time.process_time()
    result={}
    for seed in (71294,88711):
        rows,sha=panel(seed,240)
        arms={}
        for mode in ("abs","benchmark_forward","strict"):
            c=Counter(total=len(rows))
            for q,y in rows:
                try:
                    got=solve(q,mode)
                    c["right" if str(got)==y else "wrong"]+=1
                except Unsupported as e:
                    c["refused"]+=1
                    c[str(e)]+=1
            arms[mode]=c
        result[seed]={"sha256":sha,"counts":arms}
    return {"panels":result,"cpu_s":time.process_time()-now,
            "rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(),indent=2,sort_keys=True)+"\n")
