"""An opt-in learned decimal executor. Scale handling formats digits only."""
from fractions import Fraction

from batched_neural_math import step_all
from learned_finite_decimal_division import DECIMAL,divide_many

MAX_INPUT_FP=3
MAX_SCALE=6


def representation(s):
    m=DECIMAL.fullmatch(s)
    if m is None:
        return None
    whole,f=m.group(1),(m.group(2) or "").rstrip("0")
    raw=(whole+f).lstrip("0") or "0"
    if len(raw)>8:
        return None
    return raw,len(f)


def format_value(digits,scale):
    if scale==0:
        return digits.lstrip("0") or "0"
    digits=digits.zfill(scale+1)
    whole,frac=digits[:-scale],digits[-scale:].rstrip("0")
    if len(frac)>MAX_INPUT_FP:
        return None
    return (whole.lstrip("0") or "0")+("."+frac if frac else "")


def format_operands(op,a,b):
    p,q=representation(a),representation(b)
    if p is None or q is None:
        return None
    left,l=p;right,r=q
    if op in (0,1):
        common=max(l,r)
        left=left+"0"*(common-l)
        right=right+"0"*(common-r)
    elif op==2:
        common=l+r
    else:
        raise ValueError("division uses the learned digit recurrence")
    if len(left.lstrip("0"))>8 or len(right.lstrip("0"))>8 or common>MAX_SCALE:
        return None
    return (op,Fraction(int(left)),Fraction(int(right))),common


def decimal_step(core,division,ops):
    results=[None]*len(ops)
    primitive=[];indices=[];scales=[]
    ratios=[];ratio_indices=[]
    for k,(op,a,b) in enumerate(ops):
        if op==3:
            ratios.append((a,b));ratio_indices.append(k)
        else:
            ready=format_operands(op,a,b)
            if ready is not None:
                indices.append(k);primitive.append(ready[0]);scales.append(ready[1])
    if primitive:
        outputs=step_all(core,division,primitive)
        for k,scale,p in zip(indices,scales,outputs,strict=True):
            if p is not None and p.denominator==1:
                results[k]=format_value(str(p.numerator),scale)
    if ratios:
        for k,(status,value) in zip(ratio_indices,divide_many(division,core,ratios,mode="decimal-tail"),strict=True):
            if status=="finished":
                results[k]=value
    return results


def replay_decimal(plans,observations,offset,core,division,*,constants=(),cache=None):
    fixed={offset-len(constants)+i:v for i,v in enumerate(constants)}
    memory=[{**dict(enumerate(v)),**fixed} for v in observations]
    stopped={};latest={}
    if cache is None:
        cache={}
    for j,actions in enumerate(zip(*plans,strict=True)):
        good=[];updates=[]
        for k,(op,x,y) in enumerate(actions):
            if k in stopped:
                continue
            if op==4:
                stopped[k]=("finished",latest[k]) if k in latest else ("empty",None)
                continue
            a,b=memory[k].get(x),memory[k].get(y)
            if a is None or b is None:
                stopped[k]=("unknown_operands",None)
            else:
                good.append(k);updates.append((op,a,b))
        if updates:
            missing=list(dict.fromkeys(v for v in updates if v not in cache))
            if missing:
                cache.update(zip(missing,decimal_step(core,division,missing),strict=True))
            for k,u in zip(good,updates,strict=True):
                value=cache[u]
                if value is None:
                    stopped[k]=("declined",None)
                else:
                    latest[k]=value
                    memory[k][offset+j]=value
            if len(cache)>50000:
                cache.clear()
    return [stopped.get(k,("did_not_stop",None)) for k in range(len(plans))]
