"""Offline exact replay of optional scratch-fused Gauss row receipts.

Checks the original ordinary journal and the separate scratch ledger. A
bounded refusal proves only that the reported step failed the stated bounds;
it is neither completion nor a claim about other pivot paths.
"""
from fractions import Fraction

from pivot_risk_certificate import bits, fits, integer, need, parse_source, scalar, sequence, snapshot

COSTS = ("multiply", "scratch_subtract", "wide_bit_products")


def verify_fused(source, result, cap=30, *, scratch_cap=None, max_size=8):
    """Verify packed source and the raw fused/local receipt result, offline."""
    try:
        need(type(cap) is int and 1 <= cap <= 30, "invalid register cap")
        need(type(max_size) is int and 2 <= max_size <= 8, "invalid matrix cap")
        need(scratch_cap is None or type(scratch_cap) is int and cap <= scratch_cap <= 60,
             "invalid requested scratch cap")
        return _verify(source, result, cap, scratch_cap, max_size)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError) as e:
        return dict(ok=False, certificate=None, diagnostic=str(e) or type(e).__name__)


verify = verify_fused


def _primitive(attempt, key, width, values):
    c, p, r, codes, stages, trace = attempt
    need((c,p,r) == key and len(codes)==len(stages)==len(values), "wrong arithmetic coordinate or lane count")
    stops=[next((t for t,q in enumerate(path) if not fits(q,width)), -1) for path in values]
    need(tuple(map(integer,stages))==tuple(stops) and
         tuple(map(integer,codes))==tuple(1 if t<0 else -3 for t in stops),
         "ordinary arithmetic status differs from exact width bound")
    ideal=[]
    for t in range(len(values[0])):
        live=[i for i,k in enumerate(stops) if k<0 or k>=t]
        if live:
            ideal.append((t,[i for i in live if stops[i]!=t]))
    need(len(sequence(trace,2,"ordinary primitive trace"))==len(ideal),"ordinary trace length differs")
    for (t,ids,nums,dens,sign,routes),(j,want) in zip(trace,ideal,strict=True):
        need(integer(t)==j and list(map(integer,ids))==want,"ordinary lane ordering differs")
        need(tuple(nums.shape)==tuple(dens.shape)==(len(want),width)
             and len(sign)==len(routes)==len(want),"ordinary write shape differs")
        for i,n,d,s,route in zip(want,nums,dens,sign,routes,strict=True):
            need(0<=integer(route)<=3 and scalar(s,n,d,width,canon=True)==values[i][j],
                 "ordinary primitive wrong value")
    return stops


def _metadata(items, cap, fields, label):
    out={}
    for x in sequence(items,cap,label):
        need(isinstance(x,dict) and set(x)==set(fields),f"invalid {label} record")
        c,p,r=(x[k] for k in ("col","phase","row"))
        key=(integer(c),p,integer(r))
        need(key not in out,f"repeated {label}")
        out[key]=x
    return out


def _verify(source,z,cap,requested_scratch,max_size):
    initial,lo=parse_source(source,max_size=max_size)
    need(lo is not None and 1<=lo<=cap,"packed original with declared width required")
    n=len(initial); cells=n+1; shape=n,cells
    a=list(map(list,initial))
    width=lo
    pivots=sequence(z["pivots"],n,"pivots")
    states=sequence(z["records"],n*(n+1),"states")
    ordinary=sequence(z["arithmetic"],2*n*n,"ordinary journal")
    widths=sequence(z["arithmetic_widths"],2*n*n,"arithmetic widths")
    need(len(widths)==len(ordinary),"missing ordinary arithmetic width")
    shadow=_metadata(z["shadow_events"],n*n,
                     ("col","phase","row","old_width","attempt_width","reason","store_width","status"),"shadow")
    receipts=_metadata(z.get("receipt_events",()),n*n,
                       ("col","phase","row","prior_width","effective_width","reused","actual_attempts","fallback"),"receipt")
    scratch=_metadata(z.get("scratch_events",()),n*n,
                      ("col","phase","row","register_width","scratch_cap","lanes","codes","value","costs"),"scratch")
    need(requested_scratch is not None or not scratch, "unexpected scratch in strict route")
    columns=[]; growth=[]; totals={q:0 for q in COSTS}; used_scratch=set()
    si=oi=pi=attempts=0

    def state(key):
        nonlocal si
        need(si<len(states),"missing committed row state")
        c,p,r,v=states[si]; si+=1
        need((c,p,r)==key and snapshot(v,shape,width)[0]==tuple(map(tuple,a)),"committed row state differs")

    def finish_journals():
        need((si,oi,pi)==(len(states),len(ordinary),len(pivots)) and not shadow and not receipts and not scratch,
             "unused or phantom journal entries")
        need(integer(z["width"])==width and list(z["pivot_columns"])==columns,"wrong final width or pivots")
        need([tuple(x) for x in z["promotions"]]==growth and not z["early_promotions"],"wrong width growth summary")
        advertised=z.get("scratch_costs")
        if advertised is not None or used_scratch:
            need(isinstance(advertised,dict) and set(advertised)==set(COSTS) and
                 all(integer(advertised[k])==v for k,v in totals.items()), "wrong aggregate scratch costs")
        need(integer(z["calls"])==attempts+totals["multiply"]+totals["scratch_subtract"],"wrong arithmetic call count")

    def refusal(status,where):
        need(z["status"]==status and tuple(z["failure"])==where,"wrong refusal status or coordinate")
        for k in ("final","rank","augmented_rank","free_columns","free_variables","witness","contradiction","solution"):
            need(z.get(k) is None,f"refusal leaked {k}")
        finish_journals()
        return dict(ok=True,certificate="bounded_refusal" if status=="overflow" else "invalid_input_refusal",
                    diagnostic="verified bounded refusal with no row commit or final result",final_status=status,
                    scratch_rows=len(used_scratch))

    def work(key,values,inputs=None):
        nonlocal width,oi,attempts
        phase=key[1]; row=key[2]; stored=width
        event=shadow.pop(key,None); receipt=receipts.pop(key,None); fuse=scratch.pop(key,None)
        need(oi<len(ordinary) and integer(widths[oi])==stored,"missing actual narrow attempt")
        narrow=_primitive(ordinary[oi],key,stored,values);oi+=1
        steps=len(values[0])
        actual=sum(steps if t<0 else t+1 for t in narrow)
        eff=stored; stops=narrow
        if stored<cap and any(t>=0 for t in narrow):
            need(event is not None and receipt is not None and oi<len(ordinary),"missing width retry")
            need(integer(widths[oi])==cap,"wrong cap attempt width")
            eff=cap;stops=_primitive(ordinary[oi],key,eff,values);oi+=1
            need(receipt["prior_width"]==stored and receipt["effective_width"]==eff
                 and receipt["fallback"] is None,"unsupported or wrong receipt retry")
            need(integer(receipt["reused"])==actual,"wrong retained narrow evaluation count")
            actual+=sum(max(0,(steps if end<0 else end+1)-(start+1))
                        for start,end in zip(narrow,stops,strict=True) if start>=0)
            need(integer(receipt["actual_attempts"])==actual,"wrong actual receipt attempt count")
        else:
            need(event is None and receipt is None,"phantom receipt or shadow event")
        attempts+=actual
        effective=list(stops)
        if fuse is not None:
            need(phase=="eliminate" and eff==cap and inputs is not None,"scratch used outside cap elimination")
            need(integer(fuse["register_width"])==eff,"wrong scratch write width")
            sc=integer(fuse["scratch_cap"])
            need(eff<=sc<=60 and (requested_scratch is None or requested_scratch==sc),"wrong scratch bound")
            ids=list(map(integer,fuse["lanes"]))
            need(ids and ids==[i for i,t in enumerate(stops) if t==0],"wrong scratch lane eligibility")
            codes=list(map(integer,fuse["codes"]))
            need(len(codes)==len(ids),"wrong scratch lane count")
            ss,nn,dd=sequence(fuse["value"],3,"scratch writes")
            need(tuple(ss.shape)==(len(ids),) and tuple(nn.shape)==tuple(dd.shape)==(len(ids),eff),
                 "scratch write shape mismatch")
            subtracts=0
            for j,i in enumerate(ids):
                prod,final=values[i]
                x=inputs[i]
                # The runtime's cross-term cap is computed from magnitude lengths
                # with zero occupying one bit. Canonical exact values are a
                # lower bound on widths of any equivalent stored representations.
                xn=max(1,abs(x.numerator).bit_length()); xd=x.denominator.bit_length()
                pn=max(1,abs(prod.numerator).bit_length()); pd=prod.denominator.bit_length()
                cross=max(max(xn+pd,pn+xd)+int((x<0)!=(prod<0)),xd+pd)
                code=-3 if not fits(prod,sc) else -6 if cross>64 else -3 if not fits(final,eff) else 1
                need(codes[j]==code,"scratch status not supported by exact bounds")
                subtracts+=int(fits(prod,sc) and cross<=64)
                if code==1:
                    need(scalar(ss[j],nn[j],dd[j],eff,canon=True)==final,"scratch fused result differs")
                    effective[i]=-1
                else:
                    need(int(ss[j])==0 and bits(nn[j],eff)==bits(dd[j],eff)==0,"failed scratch lane leaked result")
            costs=fuse["costs"]; expected=dict(multiply=len(ids),scratch_subtract=subtracts,wide_bit_products=3*subtracts)
            need(isinstance(costs,dict) and set(costs)==set(expected) and
                 all(integer(costs[k])==v for k,v in expected.items()),"wrong scratch operation accounting")
            for k,v in expected.items():totals[k]+=v
            used_scratch.add(key)
        elif requested_scratch is not None:
            need(not(phase=="eliminate" and eff==cap and any(t==0 for t in stops)),"missing eligible scratch attempt")
        fail=next((i for i,t in enumerate(effective) if t>=0),None)
        if fail is None:
            target=[path[-1] for path in values]
            if not all(fits(q,stored) for q in target):
                need(eff==cap and eff>stored,"successful result outside stated storage")
                width=cap
                growth.append((*key,stored,cap))
        if event is not None:
            need(event["old_width"]==stored and event["attempt_width"]==cap and event["reason"]=="retry"
                 and event["store_width"]==width and event["status"]==("ok" if fail is None else "overflow"),
                 "shadow decision disagrees with actual result and bounds")
        if fail is not None:
            return refusal("overflow",(*key,fail,effective[fail]))
        a[row]=target
        state(key)
        return None

    for i,row in enumerate(a):
        if None in row:
            return refusal("zero_denominator",(None,"input",i,row.index(None)))

    for col in range(n):
        rk=len(columns)
        need(pi<len(pivots),"missing pivot")
        c,j=map(integer,pivots[pi]);pi+=1
        eligible={r for r in range(rk,n) if a[r][col]}
        need(c==col,"pivot columns out of order")
        if not eligible:
            need(j==-1,"pivot chosen in empty column")
            continue
        need(j in eligible,"ineligible pivot")
        if j!=rk:
            a[j],a[rk]=a[rk],a[j]
            state((col,"swap",j))
        p=a[rk][col]
        if p!=1:
            stopped=work((col,"normalize",rk),[(q/p,) for q in a[rk]])
            if stopped:return stopped
        for r in range(n):
            d=a[r][col]
            if r!=rk and d:
                stopped=work((col,"eliminate",r),[(d*y,x-d*y) for x,y in zip(a[r],a[rk],strict=True)],a[r][:])
                if stopped:return stopped
        columns.append(col)
    finish_journals()
    rank=len(columns)
    for r,c in enumerate(columns):
        need(a[r][c]==1 and not any(a[r][:c]) and sum(bool(x[c]) for x in a)==1,"not in RREF")
    need(not any(v for r in a[rank:] for v in r[:-1]),"nonzero tail coefficients")
    witness=next((i for i,r in enumerate(a) if not any(r[:-1]) and r[-1]),None)
    free=tuple(i for i in range(n) if i not in columns)
    status="none" if witness is not None else "infinite" if free else "unique"
    need(z["status"]==status and z["failure"] is None and snapshot(z["final"],shape,width)[0]==tuple(map(tuple,a)),
         "wrong result status or final matrix")
    need(integer(z["rank"])==rank and integer(z["augmented_rank"])==rank+(witness is not None)
         and tuple(z["free_columns"])==tuple(z["free_variables"])==free and z["witness"]==witness,
         "wrong result rank, free columns or witness")
    if witness is not None:
        need(snapshot(z["contradiction"],(cells,),width)[0]==tuple(a[witness]) and z.get("solution") is None,
             "wrong contradiction or inconsistent solution")
    else:
        need(z["contradiction"] is None,"spurious contradiction")
        x=[Fraction(0)]*n
        for r,c in enumerate(columns):x[c]=a[r][-1]
        need(all(sum(y*w for y,w in zip(r[:-1],x,strict=True))==r[-1] for r in initial),
             "final solution fails original system")
        if z.get("solution") is not None:
            need(status=="unique" and tuple(z["solution"])==tuple(x),"wrong explicit solution")
    return dict(ok=True,certificate="exact_replay",diagnostic="verified ordinary receipts, fused rows and final status",
                final_status=status,scratch_rows=len(used_scratch))
