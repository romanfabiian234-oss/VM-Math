"""Optional monic rescaling of width-limited learned polynomial coefficients."""

import numpy as np

from discrete_fraction_runtime import presence
from expression_eval import Unsupported


def normalize_monic(coefficients,backend,alu):
    """Return an exactly reconstructed monic tape, or the original tape.

    The input order is (A,B,C), i.e. descending degree. The original sign,
    numerator, and denominator bits must be reproduced by multiplying each
    result by A. No register is expanded or converted to a scalar number.
    The supplied ALU is called as alu(op,left,right,stage), as in the
    primitive quadratic normalizer. This never rescales any source domain.
    """
    if not isinstance(coefficients,(tuple,list)) or len(coefficients)!=3 or not callable(alu):
        raise ValueError("expected three quadratic registers and a learned ALU")
    if (not isinstance(coefficients[0],(tuple,list)) or len(coefficients[0])!=3
            or not isinstance(coefficients[0][1],np.ndarray) or coefficients[0][1].ndim!=1):
        raise ValueError("invalid leading coefficient register")
    width=len(coefficients[0][1])
    if not 1<=width<=30:
        raise ValueError("invalid monic register width")
    table=backend[0]
    receipt=dict(status="refused",reason=None,width=width,divide_calls=0,
                 multiply_calls=0,reconstructed=0)

    def freeze(a):
        return np.frombuffer(a.tobytes(),dtype=a.dtype).reshape(a.shape)

    def checked(v):
        if (not isinstance(v,(tuple,list)) or len(v)!=3
                or not isinstance(v[0],(bool,int,np.bool_,np.integer)) or v[0] not in (0,1)
                or any(not isinstance(z,np.ndarray) or z.shape!=(width,) or z.dtype.kind not in "biu"
                       or np.any((z!=0)&(z!=1)) for z in v[1:])):
            raise Unsupported("monic_register_invalid")
        sign,num,den=v
        n0=not bool(presence(num[None].astype(np.uint8,copy=False),table)[0])
        if (not presence(den[None].astype(np.uint8,copy=False),table)[0]) or (n0 and sign):
            raise Unsupported("monic_register_invalid")
        return int(sign),freeze(num),freeze(den)

    def equal(a,b):
        return a[0]==b[0] and all(np.array_equal(x,y) for x,y in zip(a[1:],b[1:],strict=True))

    def call(op,x,y,stage):
        key="divide_calls" if op==3 else "multiply_calls"
        receipt[key]+=1
        return checked(alu(op,x,y,stage))

    try:
        a,b,c=original=tuple(map(checked,coefficients))
        unit=np.zeros(width,dtype=np.uint8)
        unit[-1]=1
        unit=freeze(unit)
        one=(0,unit,unit)
        if not presence(a[1][None].astype(np.uint8,copy=False),table)[0]:
            receipt["status"]="unchanged_zero_leading"
            return coefficients,receipt
        if equal(a,one):
            receipt["status"]="unchanged_unit"
            return coefficients,receipt

        normalized=(one,call(3,b,a,("monic_divide",1)),call(3,c,a,("monic_divide",2)))
        for i,(res,ref) in enumerate(zip(normalized,original,strict=True)):
            reconstruct=call(2,res,a,("monic_rebuild",i))
            if not equal(reconstruct,ref):
                raise Unsupported("monic_reconstruction_failure")
            receipt["reconstructed"]+=1
        receipt["status"]="normalized"
        return normalized,receipt
    except (Unsupported,ValueError) as err:
        receipt["reason"]=str(err)
        return coefficients,receipt
