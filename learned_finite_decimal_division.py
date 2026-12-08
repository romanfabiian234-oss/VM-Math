"""Experimental exact finite-decimal formatting around the learned divider.

No symbolic division, product, or fallback is used to obtain a result.
Overflow, negative inputs, and nonzero predicted remainder are rejected.
"""
import re

import torch

from learned_division_selector import run_digits

DECIMAL=re.compile(r"([0-9]{1,8})(?:\.([0-9]{1,3}))?")


def digits_at_common_scale(left,right,*,integer_only=False):
    x,y=DECIMAL.fullmatch(left),DECIMAL.fullmatch(right)
    if x is None or y is None:
        return None,"syntax_or_scale"
    xl,xr=x.group(1),(x.group(2) or "").rstrip("0")
    yl,yr=y.group(1),(y.group(2) or "").rstrip("0")
    if integer_only and (xr or yr):
        return None,"fractional_operand"
    width=max(len(xr),len(yr))
    a=(xl+xr.ljust(width,"0")).lstrip("0") or "0"
    b=(yl+yr.ljust(width,"0")).lstrip("0") or "0"
    if b=="0":
        return None,"zero_divisor"
    # Moving the shared exponent is formatting both representations; the
    # ratio is unchanged. No exact arithmetic acts on the digit values.
    if len(a)>8 or len(b)>3 or len(b)==3 and b>"100":
        return None,"aligned_domain"
    return (a,b),None


def format_digits(values,tail):
    s="".join(map(str,values))
    integer,fraction=(s[:-tail],s[-tail:]) if tail else (s,"")
    integer=integer.lstrip("0") or "0"
    fraction=fraction.rstrip("0")
    return integer+("."+fraction if fraction else "")


@torch.no_grad()
def divide_many(ranker,core,operands,*,mode):
    if mode not in ("strict","integer-tail","decimal-tail"):
        raise ValueError("unregistered experimental mode")
    tail=0 if mode=="strict" else 3
    accepted=[]
    output=[None]*len(operands)
    for i,(a,b) in enumerate(operands):
        pair,reason=digits_at_common_scale(a,b,integer_only=mode!="decimal-tail")
        if pair is None:
            output[i]=(reason,None)
        else:
            accepted.append((i,*pair))
    for offset in range(0,len(accepted),64):
        chunk=accepted[offset:offset+64]
        x=torch.tensor([[int(d) for d in a.zfill(8)+"0"*tail] for _,a,_ in chunk])
        y=torch.tensor([[int(d) for d in b.zfill(3)] for _,_,b in chunk])
        quotient,residual,valid=run_digits(ranker,core,x,y)
        for (i,_,_),q,r,ok in zip(chunk,quotient.tolist(),residual.tolist(),valid.tolist(),strict=True):
            output[i]=(("neural_invalid",None) if not ok else
                       ("nonzero_neural_remainder",None) if any(r) else
                       ("finished",format_digits(q,tail)))
    return output
