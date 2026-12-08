"""Deterministic train-only semantic type labels plus untouched diagnostic splits."""
from fractions import Fraction
from hashlib import sha256
import json
from operator import add, sub, mul, truediv
from pathlib import Path
import re
from random import Random

DIMS=("count","duration","length","money")
ZERO=(0,0,0,0)
COUNT,TIME,DIST,MONEY=[tuple(int(j==i) for j in range(4)) for i in range(4)]
AXIS=(COUNT,DIST,MONEY)
ROLES=("rate","exposure","opening","loss","irrelevant","throughput","outcome")
DOMAINS=("labels","yards","dollars")
CONTEXT=((("print room","mail desk","packing bench"),("supply station","dispatch shelter","finishing counter")),
         (("survey crew","trail team","measuring rig"),("harbor party","inspection cart","mapping group")),
         (("stall operator","market renter","snack vendor"),("fair treasurer","kiosk clerk","ticket runner")))
SPLITS={"train":(False,False,False,8000,89153),
        "same_schema":(False,False,False,400,81537),
        "new_nouns":(True,False,False,400,34691),
        "new_wording":(False,True,False,400,90313),
        "joint":(True,True,False,400,38642),
        "new_structure":(True,True,True,400,28135)}
OPS=(add,sub,mul,truediv)


def algebra(axis,b,c):
    return tuple(b*x+c*y for x,y in zip(axis,TIME,strict=True))


def dims_apply(op,a,b):
    if op in (0,1):
        if a!=b:
            raise ValueError("incompatible addition or subtraction")
        return a
    if op in (2,3):
        return tuple(x+(1 if op==2 else -1)*y for x,y in zip(a,b,strict=True))
    raise ValueError("unknown operation")


def goal(unit,subtract,long):
    if subtract and long:
        return f"How many {unit} remain after the additional work and the loss?"
    if subtract:
        return f"How many {unit} did the work add after the loss?"
    return f"How many {unit} are recorded after the work?"


def make(domain,noun,style,r,t,b,c,d,reverse,subtract,long):
    axis=AXIS[domain]
    unit=DOMAINS[domain]
    noun=CONTEXT[domain][noun//3][noun%3]
    # Text-only prior: both members contain identical words and numeric
    # atoms up to order when the same rate convention is reversed.
    a,z=("minutes",unit) if reverse else (unit,"minutes")
    # Balanced diagnostic phrasing. Reversing the rate keeps exactly the
    # same token multiset, including plurality, and changes only word order.
    rate=f"{r} {a} per unit of {z}"
    # Use behavior neutral to the domain: the same entity's record can track
    # processed labels, surveyed length or earnings, never mix dimensions.
    initial=f"Their initial record lists {b} {unit}."
    exposed=f"They work for {t} minutes."
    loss=f"A correction removes {c} {unit} from the work record."
    noise=f"A separate check lasts {d} minutes and is not part of the work."
    if style==0:
        text=f"The {noun} records a pace of {rate}. {exposed} "
        text+=(initial+" " if not subtract or long else "")+(loss+" " if subtract else "")+noise
    elif style==1:
        text=f"Using the pace {rate}, the {noun} completes a work period of {t} minutes. "
        text+=(loss+" " if subtract else "")+(initial+" " if not subtract or long else "")+noise
    elif style==2:
        text=(initial+" " if not subtract or long else "")+f"The {noun} keeps up {rate} during {t} minutes of work. "
        text+=(loss+" " if subtract else "")+noise
    elif style==3:
        text=noise+f" For the session that counts, the {noun} keeps a rate of {rate} throughout {t} minutes. "
        text+=(loss+" " if subtract else "")+(initial if not subtract or long else "")
    elif style==4:
        text=f"Here is the rate used by the {noun}: {rate}. {noise} The active period takes {t} minutes. "
        text+=(initial+" " if not subtract or long else "")+(loss if subtract else "")
    else:
        text=(loss+" " if subtract else "")+f"The log from the {noun} gives {rate} as the rate for {t} minutes of effective work. "
        text+=(initial+" " if not subtract or long else "")+noise
    text=text.strip()+" "+goal(unit,subtract,long)
    by_value={r:("rate",algebra(axis,-1 if reverse else 1,1 if reverse else -1)),
              t:("exposure",TIME),b:("opening",axis),c:("loss",axis),d:("irrelevant",TIME)}
    numbers=[int(n) for n in re.findall(r"\d+",text)]
    if len(set(numbers))!=len(numbers) or not {r,t,d}<=set(numbers) or set(numbers)-set(by_value):
        raise ValueError("ambiguous numeric identity")
    values=[Fraction(x) for x in numbers]
    roles=[by_value[x][0] for x in numbers]
    dims=[by_value[x][1] for x in numbers]
    i=roles.index
    references=[(3,i("exposure"),i("rate")) if reverse else (2,i("rate"),i("exposure"))]
    root=len(values)
    if not subtract:
        references.append((0,root,i("opening")))
    elif long:
        references.extend(((0,root,i("opening")),(1,root+1,i("loss"))))
    else:
        references.append((1,root,i("loss")))
    out_dims=[]
    for op,x,y in references:
        dnew=dims_apply(op,dims[x],dims[y])
        v=OPS[op](values[x],values[y])
        if v<=0 or v.denominator!=1 or v>=10**8:
            raise ValueError("arithmetic outside learners' benign range")
        dims.append(dnew)
        values.append(v)
        out_dims.append(dnew)
    if out_dims[-1]!=axis or any(abs(x)>2 for v in dims for x in v):
        raise ValueError("inconsistent target unit")
    return {"text":text,"answer":str(values[-1]),"plan":references,"quantity_dimensions":dims[:len(numbers)],
            "quantity_roles":roles,"intermediate_dimensions":out_dims,
            "intermediate_roles":["throughput"]+["outcome"]*(len(references)-1),"domain":domain,
            "noun":noun,"style":style,"reciprocal":int(reverse),"subtraction":int(subtract),"long":int(long)}


def generate(split):
    new_nouns,new_styles,long,n,seed=SPLITS[split]
    gen=Random(seed)
    used=set()
    for i in range(n):
        domain=i%3
        style=int(new_styles)*3+((i//3)%3)
        noun=int(new_nouns)*3+((i//9)%3)
        subtract=bool((i//27)%2) or long
        while True:
            r=gen.randint(2,11)
            multiplier=gen.randint(4,27)
            t=r*multiplier
            b=gen.randint(2,55)
            c=gen.randint(1,max(1,multiplier-1))
            d=gen.randint(29,119)
            key=(domain,style,noun,subtract,r,t,b if not subtract or long else None,c if subtract else None,d)
            if len({r,t,b,c,d})!=5 or key in used:
                continue
            lane=sha256(repr(key).encode()).digest()[0]%5
            if (split=="train" and lane==0) or (split=="same_schema" and lane!=0):
                continue
            used.add(key)
            break
        pair=tuple(make(domain,noun,style,r,t,b,c,d,mode,subtract,long) for mode in (False,True))
        if pair[0]["answer"]==pair[1]["answer"]:
            raise ValueError("degenerate reciprocal contrast")
        # Pair memberships stay immutable; split never derives from case scores.
        yield {"id":f"{split}:{i:05d}","variants":pair}


def encode_split(split):
    return b"".join((json.dumps(row,sort_keys=True,separators=(",",":"))+"\n").encode() for row in generate(split))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    summary={}
    for split in SPLITS:
        b=encode_split(split)
        f=a.out/(split+".jsonl")
        if f.exists() and f.read_bytes()!=b:
            raise ValueError("refusing to replace a mismatched sealed split")
        f.write_bytes(b)
        summary[split]=dict(sha256=sha256(b).hexdigest(),pairs=SPLITS[split][3],bytes=len(b))
    print(json.dumps(summary,sort_keys=True,indent=2))
