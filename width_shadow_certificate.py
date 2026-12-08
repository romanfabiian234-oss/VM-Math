"""Exact offline replay of local-wide traces, with independent width accounting.

A canonical wide projection is only a validation representation: it neither
rewrites original events nor claims that a narrow operation ran at the cap.
"""
from collections import defaultdict

import numpy as np

from adaptive_system_width import pad
from learned_gauss_three import ERR
from pivot_risk_certificate import verify


def require(v,s):
    if not v:raise ValueError(s)


def depth(x):
    return int(np.max(np.where(x,np.arange(x.shape[-1],0,-1,dtype=np.int16),0),initial=0))


def per_lane(entry,w,lanes):
    c,k,i,codes,stages,trace=entry
    require(len(codes)==len(stages)==lanes,"lane count differs")
    observations={}
    for t,idx,num,den,sign,routes in trace:
        require(num.shape==den.shape==(len(idx),w),"actual operand trace has wrong width")
        require(len(idx)==len(routes)==len(sign),"unaligned primitive fields")
        for j,n,d,s,r in zip(idx,num,den,sign,routes,strict=True):
            key=int(j),int(t)
            require(0<=j<lanes and key not in observations,"repeated or bad lane")
            require(int(r) in (0,1,2,3),"unknown primitive route")
            observations[key]=(n,d,int(s),int(r))
    return observations


def there_is_no_earlier_cross(narrow,wide,lo,hi,lanes):
    low=per_lane(narrow,lo,lanes);high=per_lane(wide,hi,lanes)
    _,phase,_,codes,_,_=wide
    require(np.isin(codes,(-3,1)).all(),"non-width failure cannot validate shadow retry")
    low_status=narrow[3];require(np.isin(low_status,(-3,1)).all() and (-3==low_status).any(),"no actual narrow overflow")
    expected=[]
    for i,c in enumerate(codes):
        stop=-1
        for t in range(1 if phase=="normalize" else 2):
            key=(i,t);z=high.get(key)
            if z is None:
                require(c==-3 and wide[4][i]==t,"unexplained missing wide result")
                stop=t;break
            u,v,p,rr=z
            if max(depth(u),depth(v))>lo:
                stop=t;break
            require(key in low,"omitted in-width narrow result")
            n0,d0,s0,r0=low[key]
            require((s0,r0)==(p,rr) and np.array_equal(pad(n0,hi),u) and np.array_equal(pad(d0,hi),v),
                    "narrow and expanded primitive disagree")
        expected.append(stop)
    require(tuple(expected)==tuple(map(int,narrow[4])),"narrow stage does not match actual width")
    require(tuple(1 if t<0 else -3 for t in expected)==tuple(map(int,low_status)),"narrow code is inconsistent")
    require(all(expected[i]<0 or t<expected[i] for i,t in low),"narrow logged a write after failed stage")


def project_snapshot(x,cap):
    s,n,d=x
    return s.copy(),pad(n,cap),pad(d,cap)


def project_attempt(x,cap):
    c,k,i,codes,stages,events=x
    return c,k,i,codes,stages,[(t,idx,pad(n,cap),pad(d,cap),sg,rt) for t,idx,n,d,sg,rt in events]


def verify_shadow(original,z,cap=30):
    try:return _verify(original,z,cap)
    except (ValueError,IndexError,KeyError,TypeError,ArithmeticError) as e:
        return dict(ok=False,certificate=None,diagnostic=str(e))


def _verify(original,z,cap):
    initial=original[1].shape[-1];n=len(original[0]);lanes=n+1
    require(2<=n<=6 and 1<=initial<=cap<=30,"invalid storage bounds")
    wide={}
    for t in z["shadow_events"]:
        keys=("col","phase","row","old_width","attempt_width","reason","store_width","status")
        require(isinstance(t,dict) and set(t)==set(keys),"malformed width event")
        v=tuple(t[k] for k in keys)
        key=v[:3];require(key not in wide,"duplicate shadow event");wide[key]=v[3:]
    attempts=z["arithmetic"];widths=z["arithmetic_widths"]
    require(len(attempts)==len(widths),"missing actual attempt width")
    groups=[]
    for a,w in zip(attempts,widths,strict=True):
        key=tuple(a[:3])
        if not groups or groups[-1][0]!=key:groups.append((key,[]))
        groups[-1][1].append((a,w))
    raw={}
    for c,k,i,x in z["records"]:
        key=(c,k,i)
        require(key not in raw,"duplicate published state")
        raw[key]=x
    projection=[];expected_commit={};stored=initial;growth=[];events=set()
    for key,g in groups:
        require(len(g)<=2,"too many operation attempts")
        last,w=g[-1];em=wide.get(key)
        require(1<=w<=cap,"attempt width outside cap")
        obs=per_lane(last,w,lanes)
        if em is None:
            require(len(g)==1 and w==stored,"wide attempt without corresponding ledger")
            ok=bool((last[3]==1).all())
        else:
            aa,bb,reason,after,status=em
            require(aa==stored and aa<bb==w==cap,"inconsistent shadow widths")
            require(reason in ("early","retry"),"unknown shadow origin")
            if reason=="early":require(len(g)==1,"early widening already tried narrow")
            else:
                require(len(g)==2 and g[0][1]==aa,"retry lacks actual narrow attempt")
                there_is_no_earlier_cross(g[0][0],last,aa,bb,lanes)
            ok=bool((last[3]==1).all())
            fail="ok" if ok else ERR[int(next(k for k in last[3] if k!=1))]
            require(fail==status,"shadow event and real status differ")
            if ok:
                writes=[obs[(i,0 if key[1]=="normalize" else 1)] for i in range(lanes)]
                fits=max(max(depth(v),depth(d)) for v,d,_,_ in writes)<=aa
                expected=aa if fits else cap
            else:expected=aa
            require(after==expected,"stored width does not follow final operation output")
            if after>aa:growth.append((key,aa,after,reason))
            stored=after;events.add(key)
        if ok:
            require(key in raw,"completed arithmetic has no committed row")
            y=raw[key];require(y[1].shape[-1]==stored and y[2].shape[-1]==stored,"wrong committed width")
            row=key[2]
            for i in range(lanes):
                p,d,t,rr=obs[(i,0 if key[1]=="normalize" else 1)]
                require((int(y[0][row,i])==t) and np.array_equal(pad(y[1][row,i],w),p) and
                        np.array_equal(pad(y[2][row,i],w),d),"stored write differs from the actual last arithmetic value")
            expected_commit[key]=stored
        else:require(key not in raw,"failed arithmetic committed a result")
        projection.append(project_attempt(last,cap))
    require(events==set(wide),"phantom shadow event")
    require(z["width"]==stored,"wrong eventual stored width")
    require(z["final"] is None or z["final"][1].shape[-1]==stored,"wrong final stored width")
    require(len(growth)<=1,"more than one declared global growth")
    for q in ("promotions","early_promotions"):
        reason="retry" if q=="promotions" else "early"
        expected=[(*key,aa,bb) for key,aa,bb,tag in growth if tag==reason]
        require([tuple(b) for b in z.get(q,[])]==expected,"global growth summary not authoritative")
    for key,values in raw.items():
        if key[1]!="swap":require(key in expected_commit,"unaccounted raw state")
        else:
            # Swaps precede arithmetic in a column; only earlier columns
            # may by then have grown the persistent registers.
            peak=cap if growth and growth[0][0][0]<key[0] else initial
            require(values[1].shape[-1]==peak and values[2].shape[-1]==peak,"swap width not explained")
    q=dict(z,width=cap,promotions=[],early_promotions=[],arithmetic=projection,
           records=[(c,k,i,project_snapshot(x,cap)) for c,k,i,x in z["records"]],
           final=project_snapshot(z["final"],cap) if z["final"] is not None else None,
           contradiction=project_snapshot(z["contradiction"],cap) if z["contradiction"] is not None else None)
    p=verify(project_snapshot(original,cap),q)
    if p["ok"]:p["projection"]="validated exact replay and separately checked actual stored and attempted widths"
    return p
