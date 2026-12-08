"""Exact bounded comparison across two learned quadratic fields."""
import numpy as np

from experimental_neural_radical_interval import rational_compare
from expression_eval import Unsupported
from learned_radical_field import RadicalField
from learned_radical_order import compare, compare_rational_bound, sign


def _compatible(a,b):
    if a.width!=b.width or not np.array_equal(a.routes,b.routes):
        return False
    lhs,rhs=a.backend,b.backend
    if lhs is rhs:
        return True
    return (all(np.array_equal(x,y) for x,y in zip(lhs[1:],rhs[1:],strict=True))
            and all(np.array_equal(getattr(lhs[0],k),getattr(rhs[0],k))
                    for k in ("cmp","seen","dispatch","sub")))


def compare_crossfields(left, field_d, right, field_e):
    """Return the sign of p+q√d-r-s√e; never materialize an approximate value."""
    if not isinstance(field_d,RadicalField) or not isinstance(field_e,RadicalField):
        raise ValueError("expected two learned radical fields")
    fields=(field_d,) if field_d is field_e else (field_d,field_e)
    start=sum(f.calls for f in fields)
    products=0
    method="input"

    def out(s=None, reason=None):
        return dict(status="ok" if reason is None else "refused",sign=s,reason=reason,
                    calls=sum(f.calls for f in fields)-start,comparison_products=products,method=method)

    def checked(result):
        nonlocal products
        products+=result["comparison_products"]
        if result["status"]!="ok":
            raise Unsupported(result["reason"])
        return result["sign"]

    try:
        if not _compatible(field_d,field_e):
            raise Unsupported("incompatible_radical_fields")
        if any(not isinstance(x,(tuple,list)) or len(x)!=2 for x in (left,right)):
            raise ValueError("expected pairs of rational field registers")
        p,q=left
        r,s=right
        for field,pair in ((field_d,left),(field_e,right)):
            for value in pair:
                field._valid_scalar(value)

        q0,s0=field_d._zero(q),field_e._zero(s)
        if q0 and s0:
            method="rational"
            z,n=rational_compare(p,r,field_d.backend)
            products+=n
            return out(z)
        if q0 or s0:
            method="rational_bound"
            z=checked(compare_rational_bound(field_e,right,p) if q0 else
                      compare_rational_bound(field_d,left,r))
            return out(-z if q0 else z)
        if field_d._same(field_d.D,field_e.D):
            method="same_field"
            return out(checked(compare(field_d,left,right,mode="fallback_wide")))

        method="opposing_terms"
        alu=field_d.rational
        u=field_d.zero_reg if field_d._same(p,r) else alu(1,p,r)
        sign_a=checked(sign(field_d,(u,q),mode="fallback_wide"))
        # B= -s√e; e is rigorously positive and s isn't zero on this path.
        sign_b=1 if s[0] else -1
        if sign_a==0 or sign_a==sign_b:
            return out(sign_b)

        method="opposing_squares"
        dd=alu(2,alu(2,q,q),field_d.D)
        ee=alu(2,alu(2,s,s),field_e.D)
        if field_d._zero(u):
            method="equal_rational_part"
            delta,n=rational_compare(dd,ee,field_d.backend)
            products+=n
        else:
            u_sq=alu(2,u,u)
            center=alu(1,alu(0,u_sq,dd),ee)
            uq=alu(2,u,q)
            twice_uq=alu(0,uq,uq)
            delta=checked(sign(field_d,(center,twice_uq),mode="fallback_wide"))
        return out(delta if sign_a>0 else -delta)
    except Unsupported as exc:
        return out(reason=str(exc))


def compare_crossfields_wide(left, field_d, right, field_e, *, engine="schoolbook"):
    """Compare two learned quadratic-field values using bounded integer scratch.

    Let d=dn/dd, e=en/ed and let T be the positive product of the four
    scalar denominators and dd,ed. The signed comparison is equivalent to
    P + Q*sqrt(D) + R*sqrt(E), where D=dn*dd and E=en*ed. Coefficients
    P=T*(p-r), Q=T*q/dd, R=-T*s/ed are constructed by omitting known
    denominator factors, not by division. The field registers remain unmodified.

    For w-bit input registers: P <= 6w+1 bits, Q,R <= 5w, D,E <= 2w.
    For opposing A=P+Q*sqrt(D), B=R*sqrt(E), A²-B² is
    C+H*sqrt(D), where C=P²+Q²D-R²E needs <=12w+3 bits and H=2PQ
    needs <=11w+2. Testing C² against H²D needs at most 24w+6 bits.
    Every wide allocation is checked against that bound before execution.
    The optional sparse engine uses the same learned enable/adder tables;
    it omits disabled multiplier columns after verifying their zero output.
    """
    from discrete_fraction_runtime import compare_lanes
    from discrete_gcd_runtime import subtract_lanes
    from discrete_rational_runtime import add_bits
    from fused_row_scratch import _wide_product

    if not isinstance(field_d, RadicalField) or not isinstance(field_e, RadicalField):
        raise ValueError("expected two learned radical fields")
    if engine not in ("schoolbook","sparse"):
        raise ValueError("unknown crossfield product engine")
    cap = 24*field_d.width+6
    peak, products, adds, subtracts, comparisons = 0, 0, 0, 0, 0
    iterations, zero_skips, baseline_iterations = 0, 0, 0
    method = "input"
    zero = np.zeros((1,1), dtype=np.uint8)
    one = np.ones((1,1), dtype=np.uint8)

    def out(z=None, reason=None):
        return dict(status="ok" if reason is None else "refused", sign=z, reason=reason,
                    calls=0, comparison_products=products, method=method,
                    scratch_max_bits=peak, scratch_cap_bits=cap,
                    scratch_additions=adds, scratch_subtractions=subtracts,
                    scratch_comparisons=comparisons, engine=engine,
                    product_iterations=iterations, zero_multiplier_columns_skipped=zero_skips,
                    schoolbook_iterations_estimate=baseline_iterations)

    def enforce(width):
        nonlocal peak
        if not 1 <= width <= cap:
            raise Unsupported("radical_crossfield_scratch_overflow")
        peak = max(peak,width)

    def trim(x):
        nz = np.flatnonzero(x[0])
        return x[:,nz[0]:] if nz.size else zero

    def use(bits):
        x = trim(bits[None].astype(np.uint8, copy=False))
        enforce(x.shape[1])
        return x

    def unsigned_sign(m):
        return int(m.shape[1] != 1 or bool(m[0,0]))

    def signed(negative,m):
        return bool(negative) if unsigned_sign(m) else False,m

    def scalar_sign(x):
        return (-1 if x[0] else 1) if unsigned_sign(x[1]) else 0

    def negate(x):
        return signed(not x[0],x[1])

    def sparse_product(a,b):
        nonlocal iterations,zero_skips
        # Use the operand with fewer active bits as multiplier. Width is
        # only a tie-break; output placement is still full MSB-first.
        if (np.count_nonzero(a),a.shape[1]) < (np.count_nonzero(b),b.shape[1]):
            a,b = b,a
        wa,wb = a.shape[1],b.shape[1]
        out = np.zeros((1,wa+wb),dtype=np.uint8)
        carry = np.zeros(1,dtype=np.uint8)
        active = np.flatnonzero(b[0])
        zero_skips += wb-len(active)
        for pos in active[::-1]:
            start = pos+1   # wb - shift, where shift = wb - 1 - pos.
            digit = enable[a,b[:,pos,None]]
            shifted = np.zeros_like(out)
            shifted[:,start:start+wa] = digit
            out,c = add_bits(out,shifted,adder)
            carry |= c
            iterations += 1
        return out,carry

    def product(*items):
        nonlocal products,iterations,baseline_iterations
        if any(not unsigned_sign(m) for m in items):
            return zero
        acc = one
        for m in items:
            if m.shape[1] == 1:  # nonzero one is the only remaining 1-bit integer
                continue
            if acc.shape[1] == 1:
                enforce(m.shape[1])
                acc = m
                continue
            enforce(acc.shape[1]+m.shape[1])
            regular = min(acc.shape[1],m.shape[1])
            baseline_iterations += regular
            if engine == "sparse":
                z,carry = sparse_product(acc,m)
            else:
                z,carry = _wide_product(acc,m,adder,enable)
                iterations += regular
            products += 1
            if carry.any():
                raise Unsupported("radical_crossfield_product_error")
            acc = trim(z)
        return acc

    def padded(m,width):
        return m if m.shape[1] == width else np.pad(m,((0,0),(width-m.shape[1],0)))

    def compare_mag(a,b):
        nonlocal comparisons
        width = max(a.shape[1],b.shape[1])
        enforce(width)
        comparisons += 1
        rel = int(compare_lanes(padded(a,width),padded(b,width),tables)[0])
        if rel not in (0,1,2):
            raise Unsupported("radical_crossfield_compare_error")
        return rel-1

    def signed_add(x,y):
        nonlocal adds,subtracts
        if not scalar_sign(x):
            return y
        if not scalar_sign(y):
            return x
        a,b = x[1],y[1]
        width = max(a.shape[1],b.shape[1])
        if x[0] == y[0]:
            enforce(width+1)
            z,carry = add_bits(padded(a,width+1),padded(b,width+1),adder)
            adds += 1
        else:
            cmp = compare_mag(a,b)
            if not cmp:
                return False,zero
            if cmp < 0:
                a,b = b,a
                x = y
            enforce(width)
            z,carry = subtract_lanes(padded(a,width),padded(b,width),tables.sub)
            subtracts += 1
        if carry.any():
            raise Unsupported("radical_crossfield_add_sub_error")
        return signed(x[0],trim(z))

    def radical_sign(a,b,rad):
        sign_x,sign_y = scalar_sign(a),scalar_sign(b)
        if not sign_x or not sign_y or sign_x == sign_y:
            return sign_x or sign_y
        cmp = compare_mag(product(a[1],a[1]),product(b[1],b[1],rad))
        return sign_x if cmp>0 else sign_y if cmp<0 else 0

    try:
        if not _compatible(field_d,field_e):
            raise Unsupported("incompatible_radical_fields")
        if any(not isinstance(x,(tuple,list)) or len(x)!=2 for x in (left,right)):
            raise ValueError("expected pairs of rational field registers")
        p,q = left
        r,s = right
        for f,pair in ((field_d,left),(field_e,right)):
            for reg in pair:
                f._valid_scalar(reg)
        tables,_,adder,enable = field_d.backend
        if engine == "sparse" and (enable.shape != (2,2) or np.any(enable[:,0] != 0)):
            raise Unsupported("radical_crossfield_sparse_zero_gate_error")
        d,e = field_d.D,field_e.D
        pd,qd,rd,sd,dd,ed = (use(z[2]) for z in (p,q,r,s,d,e))

        method = "wide_integerized"
        pp = signed(p[0],product(use(p[1]),qd,rd,sd,dd,ed))
        rr = signed(not r[0],product(use(r[1]),pd,qd,sd,dd,ed))
        P = signed_add(pp,rr)
        Q = signed(q[0],product(use(q[1]),pd,rd,sd,ed))
        R = signed(not s[0],product(use(s[1]),pd,qd,rd,dd))

        # D and E are unused on some sign shortcuts; skip unrelated scratch.
        D = product(use(d[1]),dd) if scalar_sign(Q) else one
        a,b = radical_sign(P,Q,D),scalar_sign(R)
        if not a or not b or a == b:
            return out(a or b)

        method = "wide_integerized_opposing_squares"
        E = product(use(e[1]),ed)
        p2 = product(P[1],P[1])
        q2d = product(Q[1],Q[1],D)
        r2e = product(R[1],R[1],E)
        C = signed_add(signed_add((False,p2),(False,q2d)),signed(True,r2e))
        pq = product(P[1],Q[1])
        H = signed(P[0] != Q[0],signed_add((False,pq),(False,pq))[1])
        return out(a*radical_sign(C,H,D))
    except Unsupported as exc:
        return out(reason=str(exc))
