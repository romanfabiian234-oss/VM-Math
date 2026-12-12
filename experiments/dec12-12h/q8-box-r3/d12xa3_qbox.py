"""Q8 additive graph scores with closed-box robustness and explicit abstention.
All certificate logic is exact under the specified axis-aligned independent-score box.
The original floating scoring context must be identical on fallback. No calibration.
"""
import d12xa3_matching as X

class OutOfBand(ValueError):
    """The finite-box guarantee cannot be issued for this code."""

def encode(x,steps,z):
    X.options(x,steps,z)
    ans=bytearray()
    for row in z:
        for y in row:
            if not -4.<=y<=127/32:raise OutOfBand('clipped range')
            c=128+round(32*y)
            if not 0<c<255:raise OutOfBand('endpoint code')
            ans.append(c)
    return bytes(ans)

def unpack(x,steps,raw):
    if (type(x)is not tuple or type(steps)is not tuple or
            not 3<=len(x)<=6 or not 1<=len(steps)<=16):raise ValueError('shape')
    s=len(x)+len(steps)-1;e=2*len(steps)
    if type(raw)is not bytes or len(raw)!=e*s:raise ValueError('Q8 byte layout')
    if 0 in raw or 255 in raw:raise OutOfBand('endpoint code')
    return tuple(tuple((c-128)/32 for c in raw[t:t+s])for t in range(0,e*s,s))

def adverse(q,g):
    return tuple(tuple(v+(-1/64 if k==j else 1/64)for k,v in enumerate(row))for j,row in zip(g,q))

def sufficient(options,g,raw,s,n,prices):
    # Work in code units. A distinct rival's gap worsens by one whole unit.
    price=[0]*s
    if prices:
        count=[0]*s
        for j in g:count[j]+=1
        for t,(j,row) in enumerate(zip(g,options)):
            if j>=n and count[j]==1:
                for k in row:
                    if k!=j:price[j]=max(price[j],raw[t*s+k]+1-raw[t*s+j])
    for t,(j,row) in enumerate(zip(g,options)):
        best=raw[t*s+j]+price[j]
        for k in row:
            if k!=j:
                other=raw[t*s+k]+price[k]+1
                if other>best or (other==best and k<j):return False
    return True

def decide(x,steps,raw,mode='box'):
    """Return (nominal, certified, challenger_or_None); never use nominal alone as a certificate."""
    if type(mode)is not str or mode not in ('box','price','local'):raise ValueError('mode')
    q=unpack(x,steps,raw)
    g=X.action(x,steps,q)
    if mode=='box':
        h=X.action(x,steps,adverse(q,g))
        return g,h==g,h if h!=g else None
    opts=X.options(x,steps,q)
    return g,sufficient(opts,g,raw,len(q[0]),len(x),mode=='price'),None

def select(x,steps,raw,full_scores,mode='box'):
    """Trusted cached bytes only: caller ensures raw was encoded from this exact context.
    full_scores is a zero-argument getter used only on abstention or endpoint refusal.
    Structural/type errors propagate. No authentication, stale-cache or I/O guarantee.
    """
    try:
        g,certain,_=decide(x,steps,raw,mode)
    except OutOfBand:
        certain=False
    if certain:return g,False
    return X.action(x,steps,full_scores()),True
