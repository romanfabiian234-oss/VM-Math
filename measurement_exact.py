"""Bounded exact conversion of explicit measurements on an external generator."""
import argparse
from collections import Counter
from fractions import Fraction as Q
import hashlib
import json
import math
from pathlib import Path
import random
import re
import resource
import time

from expression_eval import Unsupported

UNITS={}
def group(kind, entries):
    for name,short,amount in entries:
        for alias in (name,short,{"century":"centuries","millennium":"millennia"}.get(name,name+"s")):
            if alias:UNITS[alias]=(kind,Q(amount))

group("length",(("meter","m",1),("kilometer","km",1000),("centimeter","cm","1/100"),
    ("millimeter","mm","1/1000"),("micrometer","um","1/1000000"),("nanometer","nm","1/1000000000")))
group("duration",(("second","s",1),("minute","",60),("hour","",3600),("day","",86400),
    ("week","",604800),("millisecond","ms","1/1000"),("microsecond","us","1/1000000"),
    ("nanosecond","ns","1/1000000000")))
group("nominal_calendar",(("year","",12),("month","",1),("decade","",120),("century","",1200),("millennium","",12000)))
group("mass",(("gram","g",1),("kilogram","kg",1000),("tonne","t",10**6),
    ("milligram","mg","1/1000"),("microgram","ug","1/1000000"),("nanogram","ng","1/1000000000")))
group("volume",(("litre","l",1),("millilitre","ml","1/1000")))

FORMS=tuple(re.compile(x,re.I) for x in (
    r"How many (?P<target>[a-z]+) (?:are there )?in (?P<src>.+)\?",
    r"What is (?P<src>.+) in (?P<target>[a-z]+)\?",
    r"Convert (?P<src>.+) to (?P<target>[a-z]+)\.",
))
NUM=r"(?:\d{1,15}/\d{1,12}|\d{1,15}(?:\.\d{1,15})?)"
MEASURE=re.compile(r"(?P<n>"+NUM+r")(?:(?: of a )|\s*)(?P<unit>[a-z]+)",re.I)

def extract(text):
    if not isinstance(text,str) or len(text)>190:
        raise Unsupported("length")
    for rule in FORMS:
        m=rule.fullmatch(text)
        if m:
            p=MEASURE.fullmatch(m["src"])
            if not p:
                raise Unsupported("amount_form")
            source,target=p["unit"].lower(),m["target"].lower()
            if source not in UNITS or target not in UNITS:
                raise Unsupported("unknown_unit")
            a,sa=UNITS[source]
            b,sb=UNITS[target]
            if a!=b:
                raise Unsupported("dimension_mismatch")
            return Q(p["n"]),sa,sb,a
    raise Unsupported("question_form")


def solve(text):
    n,a,b,dimension=extract(text)
    result=n*a/b
    if result*b/a!=n:
        raise RuntimeError("conversion certificate")
    return result


def panel(seed,n,extra):
    import numpy as np
    from mathematics_dataset import generate_settings
    from mathematics_dataset.modules import measurement
    np.random.seed(seed)
    random.seed(seed)
    maker=(measurement.test_extra() if extra else measurement.test())["conversion"]
    rows=[]
    for _ in range(n*7):
        if len(rows)==n:break
        p=maker()
        q,a=str(p.question),str(p.answer)
        if len(q)<=generate_settings.MAX_QUESTION_LENGTH and len(a)<=generate_settings.MAX_ANSWER_LENGTH:
            rows.append((q,a))
    if len(rows)!=n:
        raise RuntimeError("bounded panel not filled")
    digest=hashlib.sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
    return rows,digest


def run():
    start=time.process_time()
    result={}
    for label,seed,n,extra in (("ordinary",77332,350,False),("extrapolation",22171,150,True)):
        rows,digest=panel(seed,n,extra)
        c=Counter(total=len(rows))
        for q,a in rows:
            expected=Q(a)
            try:
                value,scale,to,kind=extract(q)
                got=solve(q)
                approx=float(value)*float(scale)/float(to)
            except (Unsupported,ArithmeticError,ValueError) as e:
                c["refused"]+=1
                c[str(e) if isinstance(e,Unsupported) else type(e).__name__]+=1
                continue
            c["right" if got==expected else "wrong"]+=1
            c["float_exact_binary"]+=int(math.isfinite(approx) and Q(approx)==expected)
            c["float_tolerance"]+=int(math.isclose(approx,float(expected),rel_tol=1e-12,abs_tol=1e-15))
            c["unit_"+kind]+=1
        result[label]={"seed":seed,"sha256":digest,"counts":c}
    return {"panels":result,"cpu_s":time.process_time()-start,"rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(run(),indent=2,sort_keys=True)+"\n")
