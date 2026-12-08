"""Original typed register-control TRAIN and generated development examples.

The interpreter below is an offline label producer only. A public program
contains initial registers, a bit width, arbitrary physical instruction
addresses, and the typed graph. Trace/final/status are reference labels
and must never be supplied to a rollout policy.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random


SCHEMA="vm-adaptive-control-program-data-v1"
WIDTHS=(12,16)
TRAIN_FAMILIES=("signed_gate","updated_gate","single_lap","straight_line")
DEV_FAMILIES=("nested_threshold","nested_milestone","nested_two_guards")


def _alu(op,dst,left,right,nxt):
    return dict(op=op,dst=dst,left=left,right=right,next=nxt)


def _branch(left,right,kind,yes,no):
    return dict(op="branch",left=left,right=right,kind=kind,yes=yes,no=no)


def _halt():
    return dict(op="halt")


def _layout(graph,values,addresses,regs,order):
    physical=[0]*6
    for i,v in enumerate(values): physical[regs[i]]=v
    program=[]
    for j in order:
        prefix=dict(address=addresses[j])
        for k,v in graph[j].items():
            if k in ("dst","left","right"):
                v=regs[v]
            elif k in ("next","yes","no"):
                v=addresses[v]
            prefix[k]=v
        program.append(prefix)
    return physical,program


def public_row(row):
    return {k:row[k] for k in ("id","parent","width","entry","registers","program")}


def reference(registers,program,entry,width,*,step_cap=96):
    """Compute offline exact signed-integer labels; never called at inference."""
    if type(width) is not int or width not in WIDTHS or len(registers)!=6:
        raise ValueError("control register bound")
    if any(type(x) is not int for x in registers):
        raise ValueError("expected signed integer registers")
    bound=(1<<(width-1))-1
    if any(not -bound-1 <= x <= bound for x in registers):
        raise ValueError("initial signed width exceeded")
    states={ins["address"]:ins for ins in program}
    if (not 1<=len(states)<=16 or len(states)!=len(program) or entry not in states
            or any(type(x) is not int or not 0<=x<=15 for x in states)):
        raise ValueError("bad physical control addresses")
    value=list(registers)
    trace=[];seen=set()
    pc=entry
    for _ in range(step_cap):
        signature=(pc,tuple(value))
        if signature in seen:
            raise ValueError("reference cycle")
        seen.add(signature)
        ins=states[pc];op=ins["op"]
        before=value.copy()
        branch=None
        if op=="halt":
            nxt=None
        elif op=="branch":
            x,y=(value[ins[k]] for k in ("left","right"))
            branch={"lt":lambda:x<y,"le":lambda:x<=y,"eq":lambda:x==y}[ins["kind"]]()
            nxt=ins["yes" if branch else "no"]
        elif op in ("add","sub"):
            x,y=(value[ins[k]] for k in ("left","right"))
            z=x+y if op=="add" else x-y
            if not -bound-1<=z<=bound:
                raise ValueError("reference arithmetic overflow")
            value[ins["dst"]]=z
            nxt=ins["next"]
        else:
            raise ValueError("unexpected instruction")
        trace.append(dict(address=pc,op=op,before=before,after=value.copy(),next=nxt,branch=branch))
        if op=="halt":
            return trace,value.copy()
        if nxt not in states:
            raise ValueError("dangling control edge")
        pc=nxt
    raise ValueError("reference exceeded step cap")


def _gate_pair(rng,i):
    kind=("lt","le","eq")[(i//len(TRAIN_FAMILIES))%3]
    pivot=rng.randint(-22,22);delta=rng.randint(1,9)
    good=(pivot if kind=="eq" or (kind=="le" and i%2==0) else pivot-delta)
    bad=pivot if kind=="lt" and rng.random()<.5 else pivot+delta
    base=[0,pivot,rng.randint(-18,19),rng.randint(1,12),rng.randint(-4,9),rng.randint(-11,11)]
    code=[_branch(0,1,kind,1,2),_alu("add",4,2,3,3),_alu("sub",4,2,3,3),_halt()]
    return code,([good,*base[1:]],[bad,*base[1:]]),None


def _updated_pair(rng,i):
    kind=("lt","le","eq")[(i//len(TRAIN_FAMILIES))%3]
    op=rng.choice(("add","sub"))
    anchor=rng.randint(-12,12); right=rng.randint(-10,10);delta=rng.randint(1,7)
    # Set the post-ALU value on either side of the comparison boundary.
    good=anchor if kind=="eq" else anchor-delta
    bad=anchor if kind=="lt" and rng.random()<.5 else anchor+delta
    inv=lambda target:target-right if op=="add" else target+right
    base=[0,right,anchor,rng.randint(-15,15),rng.randint(1,12),rng.randint(-7,7)]
    code=[_alu(op,3,0,1,1),_branch(3,2,kind,2,3),
          _alu("add",5,3,4,4),_alu("sub",5,3,4,4),_halt()]
    return code,([inv(good),*base[1:]],[inv(bad),*base[1:]]),None


def _lap_pair(rng,i):
    kind=rng.choice(("lt","le")); bound=rng.randint(-10,10);step=rng.randint(1,9)
    x=bound-step if kind=="lt" else bound
    out=bound if kind=="lt" else bound+1
    same=[bound,step,rng.randint(-10,10),rng.randint(-10,10),rng.randint(-10,10)]
    code=[_branch(0,1,kind,1,2),_alu("add",0,0,2,0),_halt()]
    return code,([x,*same],[out,*same]),None


def _line_pair(rng,i):
    n=rng.randrange(1,4)
    code=[_alu(rng.choice(("add","sub")),rng.randrange(6),rng.randrange(6),rng.randrange(6),j+1)
          for j in range(n)]+[_halt()]
    before=[rng.randint(-20,20) for _ in range(6)]
    changed=before.copy();changed[code[0]["left"]]+=rng.randint(1,7)
    return code,(before,changed),None


def _dev_threshold(rng,n,c,step,s):
    # Counter, bound, step, accumulator, bump, pivot. The inner condition
    # naturally flips many times though instruction addresses are unchanged.
    code=[_branch(0,1,"lt",1,5),_branch(3,5,"le",2,3),
          _alu("add",3,3,4,4),_alu("sub",3,3,4,4),
          _alu("add",0,0,2,0),_halt()]
    bump=rng.randrange(2,17); pivot=rng.randint(-120,120)
    base=[c,c+n*step,step,pivot,bump,pivot]
    other=base.copy();other[3]=pivot+bump
    return code,(base,other),n


def _dev_milestone(rng,n,c,step,s):
    # Same number of visits; one equality-driven distinct successor occurs
    # at a different runtime iteration after changing only one register.
    code=[_branch(0,1,"lt",1,5),_branch(0,5,"eq",2,3),
          _alu("sub",3,3,4,4),_alu("add",3,3,4,4),
          _alu("add",0,0,2,0),_halt()]
    bump=rng.randrange(2,25);acc=rng.randint(-160,160)
    base=[c,c+n*step,step,acc,bump,c+step]
    other=base.copy();other[5]=c+(n-2)*step
    return code,(base,other),n


def _dev_two(rng,n,c,step,s):
    # Route changes after a counter boundary and depends jointly on a second
    # signed comparison. One path sees a third conditional instruction.
    code=[_branch(0,1,"lt",1,7),_branch(0,5,"lt",2,3),
          _branch(3,4,"le",4,5),_branch(3,4,"eq",5,4),
          _alu("add",3,3,4,6),_alu("sub",3,3,4,6),
          _alu("add",0,0,2,0),_halt()]
    bump=rng.randrange(3,20)
    base=[c,c+n*step,step,bump,bump,c+step*(n//2)]
    other=base.copy();other[3]=-bump;other[5]=c+step*(n-2)
    return code,(base,other),n


def _rows(seed,parents,split):
    if type(seed) is not int or not 0<=seed<2**31 or type(parents) is not int or not 1<=parents<=160:
        raise ValueError("bounded original control generator")
    output=[]
    for i in range(parents):
        rng=random.Random(int.from_bytes(sha256(f"{SCHEMA}:{split}:{seed}:{i}".encode()).digest()[:16],"little"))
        width=rng.choice(WIDTHS)
        if split=="train":
            k=i%len(TRAIN_FAMILIES)
            family=TRAIN_FAMILIES[k]
            graph,states,n=(_gate_pair,_updated_pair,_lap_pair,_line_pair)[k](rng,i)
        else:
            k=i%len(DEV_FAMILIES)
            family=DEV_FAMILIES[k]
            n=5+(i//len(DEV_FAMILIES))%4
            graph,states,n=(_dev_threshold,_dev_milestone,_dev_two)[k](rng,n,rng.randint(-170,90),rng.randrange(1,10),i)
        addresses=rng.sample(range(16),len(graph))
        register_ids=rng.sample(range(6),6)
        order=rng.sample(range(len(graph)),len(graph))
        variants=list(states)
        if rng.random()<.5:
            variants.reverse()
        parent=f"adaptive-control-{split}-{seed}-{i:03}"
        for j,raw in enumerate(variants):
            regs,program=_layout(graph,raw,addresses,register_ids,order)
            trace,final=reference(regs,program,addresses[0],width)
            if split=="train" and not 2<=len(trace)<=4:
                raise ValueError("train dynamic step bound")
            if n is not None:
                repeats=sum(e["address"]==addresses[0] and e["branch"] is True for e in trace)
                if repeats!=n:
                    raise ValueError("generated held loop count disagrees")
            row=dict(id=parent+"-"+"ab"[j],parent=parent,family=family,width=width,entry=addresses[0],
                     registers=regs,program=program,trace=trace,final=final,status="halted",loop_repeats=n)
            output.append(row)
    return output


def training_rows(seed=37,parents=128):
    return _rows(seed,parents,"train")


def development_rows(seed=37,parents=24):
    return _rows(seed,parents,"dev")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--parents",type=int)
    p.add_argument("--split",choices=("train","dev"),default="train")
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    parents=a.parents if a.parents is not None else (128 if a.split=="train" else 24)
    rows=_rows(a.seed,parents,a.split)
    payload=dict(schema=SCHEMA,split=a.split,parents=parents,seed=a.seed,rows=rows)
    raw=(json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_bytes(raw);tmp.replace(a.out)
    print(json.dumps(dict(rows=len(rows),sha256=sha256(raw).hexdigest(),families=Counter(r["family"] for r in rows)),
                     sort_keys=True))


if __name__=="__main__":
    main()
