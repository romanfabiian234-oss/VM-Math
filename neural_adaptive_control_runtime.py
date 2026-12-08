"""Bounded arithmetic VM: a learned branch proposal, independently verified."""
import numpy as np

from discrete_fraction_runtime import compare_lanes
from discrete_gcd_runtime import subtract_lanes
from discrete_rational_runtime import add_bits
from experimental_neural_radical_interval import pack_bound
from train_polynomial_pointer_compiler import Arithmetic, WIDTH


def verified_table(table):
    expected=np.empty((3,2,2),dtype=np.uint8)
    for i in range(3):
        for a in range(2):
            for b in range(2):
                expected[i,a,b]=i if i!=1 or a==b else 0 if a<b else 2
    if not np.array_equal(table.cmp,expected):
        raise ValueError("frozen comparator failed complete transition validation")


def _guard_word(x,width):
    sign,n,d=x
    if (type(sign) is not int or sign not in (0,1) or n.shape!=(WIDTH,) or d.shape!=(WIDTH,) or
           np.any(n>1) or np.any(d[:-1]) or d[-1]!=1):
        raise ValueError("unverified integer register")
    if np.any(n[:-width]) or (n[-width] and (not sign or np.any(n[-width+1:]))) or (sign and not np.any(n)):
        raise ValueError("control register width overflow or noncanonical zero")
    return sign,n[-width:].copy()


def _relation(left,right,table):
    ls,l=left;rs,r=right
    if ls!=rs:return 0 if ls else 2
    v=int(compare_lanes(l[None],r[None],table)[0])
    if v not in (0,1,2):raise ValueError("invalid learned comparator transition")
    return 2-v if ls else v


class LearnedIntegerDispatch:
    """Remove denominator-one work only after verifying each learned cell."""
    def __init__(self,backend,routes):
        table,_,adder,_=backend
        for a in (0,1):
            for b in (0,1):
                for carry in (0,1):
                    d=a-b-carry
                    if int(adder[a,b,carry])!=a+b+carry or int(table.sub[a,b,carry])!=((d&1)|((d<0)<<1)):
                        raise ValueError("learned arithmetic cell failed signed integer attestation")
                for op in (0,1):
                    if int(routes[op,a,b])!=(op^a^b):
                        raise ValueError("learned signed route failed attestation")
        self.ar=adder
        self.table=table
        self.route=routes
        self.calls=0

    def dispatch(self,op,ls,rs):
        out=[]
        for left,right in zip(ls,rs,strict=True):
            a,b=left[1][None],right[1][None]
            route=int(self.route[op,left[0],right[0]])
            flag=False
            if not route:
                n,carry=add_bits(a,b,self.ar)
            else:
                flag=int(compare_lanes(a,b,self.table)[0])==0
                n,carry=subtract_lanes(b if flag else a,a if flag else b,self.table.sub)
            if carry[0]:raise ValueError("control integer carry or borrow outside register")
            sign=int(self.ar[left[0],int(flag),0]&1) if np.any(n) else 0
            out.append((sign,n[0],left[2]))
        self.calls+=len(out)
        return tuple(out)


def validate_program(row,*,width_cap=16):
    w=row["width"]; init=row["registers"]; entry=row["entry"]; nodes=row["program"]
    if (type(width_cap) is not int or width_cap not in (16,24) or type(w) is not int or not 6<=w<=width_cap or not isinstance(init,list) or len(init)!=6 or
           any(type(v) is not int or not -(1<<(w-1))<=v<1<<(w-1) for v in init) or
           not isinstance(nodes,list) or not 2<=len(nodes)<=16 or type(entry) is not int):
        raise ValueError("malformed bounded control graph")
    out={}
    for z in nodes:
        if not isinstance(z,dict):raise ValueError("invalid control node")
        a,k=z.get("address"),z.get("op")
        if type(a) is not int or a in out or not 0<=a<128:raise ValueError("duplicate or invalid control address")
        schema={"add":{"dst","left","right","next"},"sub":{"dst","left","right","next"},
                "branch":{"kind","left","right","yes","no"},"halt":set()}.get(k)
        if schema is None or z.keys()!=schema|{"op","address"}:raise ValueError("wrong control field")
        if any(type(z[x]) is not int or not 0<=z[x]<6 for x in schema&{"left","right","dst"}):
            raise ValueError("bad physical register address")
        if k=="branch" and (z["kind"] not in ("lt","le","eq") or z["yes"]==z["no"]):
            raise ValueError("invalid branch")
        out[a]=z
    if entry not in out or sum(z["op"]=="halt" for z in out.values())!=1:
        raise ValueError("missing entry or unique halt")
    for z in out.values():
        for t in ("next","yes","no"):
            if t in z and (type(z[t]) is not int or z[t] not in out):
                raise ValueError("invalid control link")
    return out,w,entry,init


def rollout(row,backend,routes,model,choose,*,step_cap=128,trace=False,width_cap=16,integer_only=False):
    """Propose branch using model only; fail closed on an uncertified decision."""
    ar=Arithmetic(backend,routes)
    table=backend[0]
    visits,branches,events=0,0,[]
    def result(status,reason=None,values=None):
        return dict(status=status,reason=reason,registers=values,trace=events,
                    steps=visits,branches=branches,learned_alu_dispatches=ar.calls)
    try:
        verified_table(table)
        if integer_only:
            ar=LearnedIntegerDispatch(backend,routes)
        nodes,width,pc,initial=validate_program(row,width_cap=width_cap)
        if type(step_cap) is not int or not 1<=step_cap<=128:
            raise ValueError("invalid step bound")
        v=[pack_bound(str(x),WIDTH) for x in initial]
        for _ in range(step_cap):
            visits+=1
            z=nodes[pc]
            op=z["op"]
            prev=list(v) if trace else None
            old=pc;decision=None
            if op=="halt":
                if trace:events.append(dict(address=pc,op=op,before=prev,after=list(v),next=None,branch=None))
                return result("halted",values=v)
            a,b=v[z["left"]],v[z["right"]]
            left,right=_guard_word(a,width),_guard_word(b,width)
            if op=="branch":
                branches+=1
                kind=z["kind"]
                decision=choose(model,left,right,kind)
                if type(decision) is not bool:
                    raise ValueError("invalid neural branch proposal")
                true_order=_relation(left,right,table)
                true_branch={"lt":true_order==0,"le":true_order<=1,"eq":true_order==1}[kind]
                if decision!=true_branch:
                    return result("refused","unverified_neural_branch")
                pc=z["yes"] if decision else z["no"]
            else:
                v[z["dst"]]=ar.dispatch(0 if op=="add" else 1,[a],[b])[0]
                _guard_word(v[z["dst"]],width)
                pc=z["next"]
            if trace:events.append(dict(address=old,op=op,before=prev,after=list(v),next=pc,branch=decision))
        return result("refused","execution_step_bound")
    except (ValueError,KeyError,TypeError) as e:
        return result("refused",str(e))
