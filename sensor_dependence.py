"""Joint likelihood of reports with a declared shared calibration error."""
from fractions import Fraction as Q
from affine_slice import rational
from noisy_probability import additive_likelihood,combine_independent


def normalize(law):
    if not law or len(law)>48 or any(type(k) is not int for k in law):
        raise ValueError('nonempty bounded integer-offset law required')
    out={k:rational(v) for k,v in law.items()}
    if any(p<0 for p in out.values()) or sum(out.values())!=1:
        raise ValueError('invalid error law')
    return {k:v for k,v in out.items() if v}


def joint_likelihood(reports,common,private):
    y=tuple(reports)
    individual=tuple(map(normalize,private))
    if not 1<=len(y)<=12 or len(y)!=len(individual) or any(type(v) is not int for v in y):
        raise ValueError('mismatched report vector')
    shared=normalize(common)
    out={}
    for hidden in {y[0]-a-b for a in shared for b in individual[0]}:
        p=Q(0)
        for offset,w0 in shared.items():
            w=w0
            for report,noise in zip(y,individual,strict=True):
                w*=noise.get(report-hidden-offset,0)
                if not w:
                    break
            p+=w
        if p:
            out[hidden]=p
    return out


def independent_marginals(reports,common,private):
    """Negative control: each marginal is right but their product can be wrong."""
    if len(reports)!=len(private):
        raise ValueError('mismatched report vector')
    shared=normalize(common)
    laws=[]
    for z,p in zip(reports,private):
        mix={}
        for a,v in shared.items():
            for b,w in normalize(p).items():
                mix[a+b]=mix.get(a+b,Q(0))+v*w
        laws.append(additive_likelihood(z,mix))
    return combine_independent(laws)
