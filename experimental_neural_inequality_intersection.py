"""Opt-in atomic intersection of two verified learned inequality charts."""

from experimental_neural_radical_interval import rational_compare
from experimental_neural_rational_inequality import solve_inequality
from expression_eval import Unsupported
from learned_radical_crossfield import compare_crossfields_wide
from learned_radical_field import RadicalField
from learned_radical_order import compare_rational_bound


def solve_intersection(left,right,syntax,model,backend,routes,*,width=24,
                       root_choose=None,primitive_cross=False,engine="schoolbook"):
    """Return a proven exact region, or refuse without any partial components.

    Endpoints use the same encoded registers as the constituent sign charts.
    None is -infinity in a lower endpoint and +infinity in an upper endpoint.
    Only learned bit comparisons are used to order finite boundary values.
    """
    if engine not in ("schoolbook","sparse"):
        raise ValueError("unknown intersection comparison engine")
    proof=dict(comparisons=0,rational_comparisons=0,mixed_comparisons=0,
               radical_comparisons=0,comparison_products=0,order_alu=0,
               scratch_max_bits=0,scratch_cap_bits=0,scratch_additions=0,
               scratch_subtractions=0,product_iterations=0,
               zero_multiplier_columns_skipped=0,schoolbook_iterations_estimate=0,
               field_validations=0,steps=0,chart_proofs={})
    out=dict(status="refused",reason=None,components=[],proof=proof,
             source_status={},source_reason={})
    try:
        charts=[]
        for side,text in (("left",left),("right",right)):
            try:
                z=solve_inequality(text,syntax,model,backend,routes,width=width,
                                   root_choose=root_choose,primitive_cross=primitive_cross)
            except Unsupported as exc:
                z=dict(status="refused",reason=str(exc))
            out["source_status"][side]=z["status"]
            out["source_reason"][side]=z.get("reason")
            proof["chart_proofs"][side]=z.get("proof",{})
            charts.append(z)
        for side,z in zip(("left","right"),charts,strict=True):
            if z["status"]!="ok":
                raise Unsupported(f'{side}_uncertified:{z.get("reason") or "unknown"}')

        fields={}
        memo={}
        bound_counts=("comparison_products","scratch_additions","scratch_subtractions",
                      "product_iterations","zero_multiplier_columns_skipped",
                      "schoolbook_iterations_estimate")

        def field(endpoint):
            d=endpoint["d"]
            key=(int(d[0]),d[1].tobytes(),d[2].tobytes())
            if key not in fields:
                f=RadicalField(d,backend,routes,fast=True)
                fields[key]=f
                proof["field_validations"]+=1
                proof["order_alu"]+=f.calls
            return fields[key]

        def finite(a,b):
            if a is b:
                return 0
            key=(id(a),id(b))
            got=memo.get(key)
            if got is not None:
                return got
            proof["comparisons"]+=1
            x,y=a["value"],b["value"]
            ak,bk=a["kind"],b["kind"]
            if ak==bk=="rational":
                proof["rational_comparisons"]+=1
                cmp,n=rational_compare(x,y,backend)
                proof["comparison_products"]+=n
            else:
                reverse=False
                if ak==bk=="radical":
                    proof["radical_comparisons"]+=1
                    z=compare_crossfields_wide(x,field(a),y,field(b),engine=engine)
                elif ak=="radical" and bk=="rational":
                    proof["mixed_comparisons"]+=1
                    z=compare_rational_bound(field(a),x,y)
                elif ak=="rational" and bk=="radical":
                    proof["mixed_comparisons"]+=1
                    z=compare_rational_bound(field(b),y,x)
                    reverse=True
                else:
                    raise Unsupported("unknown_intersection_endpoint")
                proof["order_alu"]+=z["calls"]
                for k in bound_counts:
                    proof[k]+=z.get(k,0)
                for k in ("scratch_max_bits","scratch_cap_bits"):
                    proof[k]=max(proof[k],z.get(k,0))
                for attempt in z.get("attempts",()):
                    proof["scratch_max_bits"]=max(proof["scratch_max_bits"],attempt.get("scratch_peak_bits",0))
                if z["status"]!="ok":
                    raise Unsupported(z.get("reason") or "uncertified_intersection_comparison")
                cmp=-z["sign"] if reverse else z["sign"]
            if cmp not in (-1,0,1):
                raise Unsupported("invalid_intersection_comparison")
            memo[key]=cmp
            memo[(key[1],key[0])]=-cmp
            return cmp

        def same_side(a,b,*,lower):
            if a is None:
                return 0 if b is None else -1 if lower else 1
            if b is None:
                return 1 if lower else -1
            return finite(a,b)

        c,d=(z["components"] for z in charts)
        i=j=0
        region=[]
        while i<len(c) and j<len(d):
            proof["steps"]+=1
            a,b=c[i],d[j]
            l=same_side(a["lower"],b["lower"],lower=True)
            u=same_side(a["upper"],b["upper"],lower=False)
            lo=(a if l>=0 else b)["lower"]
            hi=(a if u<=0 else b)["upper"]
            lc=(a if l>=0 else b)["lower_closed"]
            hc=(a if u<=0 else b)["upper_closed"]
            if not l:
                lc=lc and b["lower_closed"]
            if not u:
                hc=hc and b["upper_closed"]
            lc,hc=bool(lo is not None and lc),bool(hi is not None and hc)
            overlap=-1 if lo is None or hi is None else finite(lo,hi)
            if overlap<0 or (overlap==0 and lc and hc):
                if overlap==0:
                    # Keep one canonical encoded representative of the proven
                    # equality, even when two radical forms were used.
                    hi=lo
                region.append(dict(lower=lo,upper=hi,lower_closed=lc,upper_closed=hc))
            # Input chart components are maximal, sorted, and disjoint.
            # Advancing both on equal upper cuts cannot lose a boundary point.
            if u<=0:
                i+=1
            if u>=0:
                j+=1
        out.update(status="ok",components=region)
    except Unsupported as exc:
        out["reason"]=str(exc)
    return out
