"""Matched learned graph-pointer compiler for bounded quadratic coefficients.

Training labels come only from typed syntax, not the sealed arithmetic panel.
The host checks emitted operand provenance and never substitutes a failed action.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from learned_arithmetic_chain import save

SCHEMA="vm-polynomial-pointer-v1"
MAX=48
BITS=6
OPS={"+":0,"-":1,"*":2,"/":3}
WIDTH=24


def graph(postfix):
    nodes=[]; stack=[]
    for tag,x in postfix:
        if len(nodes)>=MAX:
            raise ValueError("graph_bound")
        if tag=="number":
            nodes.append((-1,-1,-1,int(x)))
        elif tag=="binary" and x in OPS and len(stack)>=2:
            b,a=stack.pop(),stack.pop()
            nodes.append((OPS[x],a,b,0))
        else:
            raise ValueError("malformed_graph")
        stack.append(len(nodes)-1)
    if len(stack)!=1:
        raise ValueError("malformed_graph")
    return nodes


def generated(rng, depth):
    if depth<=0 or rng.random()<.27:
        return [("number",str(31 if rng.random()<.42 else rng.integers(0,12)))]
    return (generated(rng,depth-1)+generated(rng,depth-1)
            +[("binary",list(OPS)[int(rng.integers(len(OPS)))])])


def features(nodes, rng):
    # Random addresses, never a symbolic equality or index-match feature.
    tags=rng.permutation(1<<BITS)[:MAX]
    codes=(((tags[:,None]>>np.arange(BITS))&1)*2-1).astype(np.float32)
    meta=np.zeros((MAX,5+2*BITS+1),dtype=np.float32)
    live=np.zeros(MAX,dtype=bool)
    for i,(op,a,b,_) in enumerate(nodes):
        meta[i,op if op>=0 else 4]=1
        meta[i,-1]=i/MAX
        if op<0:
            live[i]=True
        else:
            meta[i,5:5+BITS]=codes[a]
            meta[i,5+BITS:5+2*BITS]=codes[b]
    return meta,codes,live


def ready(nodes, live):
    mask=np.zeros(MAX,dtype=bool)
    remaining=0
    for i,(op,a,b,_) in enumerate(nodes):
        if op>=0 and not live[i]:
            remaining+=1
            mask[i]=live[a] and live[b]
    return mask,remaining


def training_case(nodes, rng):
    meta,codes,live=features(nodes,rng)
    states=[]
    while True:
        can,leftover=ready(nodes,live)
        if not leftover:
            states.append((can,live.copy(),[MAX,-100,-100,-100]))
            return meta,codes,states
        i=int(np.flatnonzero(can)[0])
        op,a,b,_=nodes[i]
        states.append((can,live.copy(),[i,a,b,op]))
        live[i]=True


def training_pool(seed):
    rng=np.random.default_rng(np.random.SeedSequence([705516,seed]))
    return [training_case(graph(generated(rng,1+i%3)),rng) for i in range(192)]


class Compiler(nn.Module):
    def __init__(self, arm):
        super().__init__()
        self.arm=arm
        self.start=nn.Parameter(torch.zeros(24))
        self.scan=nn.GRUCell(3,24)
        self.node=nn.Sequential(nn.Linear(5+2*BITS+1+24,24),nn.Tanh(),nn.Linear(24,1))
        self.stop=nn.Linear(27,1)
        self.key=nn.Linear(BITS,16,bias=False)
        self.left=nn.Linear(BITS,16,bias=False)
        self.right=nn.Linear(BITS,16,bias=False)
        self.operation=nn.Linear(5+24,4)

    def stage(self, meta, can, live, h):
        counts=torch.stack((can.sum(1)>0,can.sum(1)/MAX,live.sum(1)/MAX),1).to(meta.dtype)
        start=self.start[None].expand(len(meta),-1)
        h=self.scan(counts,h if self.arm=="recurrent" else start)
        node=self.node(torch.cat((meta,h[:,None].expand(-1,MAX,-1)),dim=-1)).squeeze(-1)
        node=node.masked_fill(~can,-1e4)
        stop=self.stop(torch.cat((counts,h),1))
        return torch.cat((node,stop),1),h

    def arguments(self, meta, keys, live, h, selected):
        row=meta[torch.arange(len(meta)),selected.clamp(max=MAX-1)]
        ka=self.left(row[:,5:5+BITS]);kb=self.right(row[:,5+BITS:5+2*BITS])
        a=(keys*ka[:,None]).sum(-1).masked_fill(~live,-1e4)
        b=(keys*kb[:,None]).sum(-1).masked_fill(~live,-1e4)
        op=self.operation(torch.cat((row[:,:5],h),1))
        return a,b,op


def loss(model,cases):
    mat,addresses,steps=zip(*cases)
    meta,addr=(torch.from_numpy(np.stack(x)) for x in (mat,addresses))
    keys=model.key(addr)
    h=model.start[None].expand(len(cases),-1)
    count=max(map(len,steps))
    can=np.zeros((count,len(cases),MAX),dtype=bool)
    live=can.copy()
    expected=np.full((count,len(cases),4),-100,dtype=np.int64)
    for j,seq in enumerate(steps):
        for k,(a,b,y) in enumerate(seq):
            can[k,j],live[k,j],expected[k,j]=a,b,y
    loss0=0.;n=0
    for c,l,y in zip(torch.from_numpy(can),torch.from_numpy(live),torch.from_numpy(expected)):
        node,h=model.stage(meta,c,l,h)
        labels=y[:,0]
        a,b,op=model.arguments(meta,keys,l,h,labels.clamp(min=0))
        for scores,ref in zip((node,a,b,op),y.T):
            loss0=loss0+F.cross_entropy(scores,ref,ignore_index=-100,reduction="sum")
        n+=int((y!=-100).sum())
    return loss0/n


class Arithmetic:
    def __init__(self, backend, routes):
        self.backend,self.routes=backend,routes
        self.calls=0
        self.zero,self.one=self.literal(0),self.literal(1)

    @staticmethod
    def literal(value):
        n=np.asarray([int(v) for v in f"{value:0{WIDTH}b}"],dtype=np.uint8)
        d=np.zeros(WIDTH,dtype=np.uint8);d[-1]=1
        return 0,n,d

    def absent(self,z):
        from discrete_fraction_runtime import presence
        return not presence(z[1][None],self.backend[0])[0]

    def dispatch(self,op,lhs,rhs):
        from four_op_register_runtime import execute
        from learned_gauss_three import ERR
        s=np.asarray([[a[0],b[0]] for a,b in zip(lhs,rhs,strict=True)],dtype=np.uint8)
        n,d=(np.asarray([[a[j],b[j]] for a,b in zip(lhs,rhs,strict=True)],dtype=np.uint8) for j in (1,2))
        program=np.tile(np.asarray([[[op,0,1]]],dtype=np.int16),(len(s),1,1))
        a,b,c,code,_,_=execute(s,n,d,program,self.backend,self.routes)
        self.calls+=len(s)
        if not (code==1).all():
            raise ValueError(ERR[int(code[code!=1][0])])
        return tuple((int(a[i]),b[i].copy(),c[i].copy()) for i in range(len(s)))

    def apply(self,op,a,b):
        if op<2:
            return self.dispatch(op,a,b)
        if op==3:
            if not all(self.absent(z) for z in b[1:]):
                raise ValueError("variable_denominator")
            return self.dispatch(3,a,(b[0],)*3)
        # Enumerate fixed convolution slots; only the learned ALU calculates.
        slots=[(i,j) for i in range(3) for j in range(3)
               if not self.absent(a[i]) and not self.absent(b[j])]
        if any(i+j>2 for i,j in slots):
            raise ValueError("degree_overflow")
        out=[self.zero]*3
        if slots:
            products=self.dispatch(2,[a[i] for i,j in slots],[b[j] for i,j in slots])
            seen=set()
            for (i,j),z in zip(slots,products,strict=True):
                k=i+j
                out[k]=self.dispatch(0,[out[k]],[z])[0] if k in seen else z
                seen.add(k)
        return tuple(out)


@torch.inference_mode()
def rollout(model,nodes,backend,routes,address_seed):
    meta,codes,live=features(nodes,np.random.default_rng(address_seed))
    meta,codes=(torch.from_numpy(x)[None] for x in (meta,codes))
    keys=model.key(codes)
    arithmetic=Arithmetic(backend,routes)
    h=model.start[None]
    values={i:((arithmetic.zero,arithmetic.one,arithmetic.zero) if v==31 else
               (arithmetic.literal(v),arithmetic.zero,arithmetic.zero))
            for i,(op,_,_,v) in enumerate(nodes) if op<0}
    events=[]
    def output(status,reason=None,coefficients=None):
        return dict(status=status,reason=reason,coefficients=coefficients,actions=events,
                    visited_nodes=len(values),alu_calls=arithmetic.calls)
    for _ in range(len(nodes)+1):
        can,remaining=ready(nodes,live)
        l=torch.from_numpy(live)[None]
        score,h=model.stage(meta,torch.from_numpy(can)[None],l,h)
        selected=score.argmax(1)
        i=int(selected[0])
        if i==MAX:
            return output("ok",coefficients=values[len(nodes)-1]) if not remaining else output("refused","premature_stop")
        a,b,op=(int(z.argmax(1)[0]) for z in model.arguments(meta,keys,l,h,selected))
        pred=(op,a,b)
        action=dict(node=i,op=op,left=a,right=b,coefficients=None)
        events.append(action)
        if not can[i] or pred!=nodes[i][:3]:
            return output("refused","pointer_or_opcode_mismatch")
        try:
            values[i]=arithmetic.apply(op,values[a],values[b])
        except ValueError as e:
            return output("refused",str(e))
        action["coefficients"]=values[i]
        live[i]=True
    return output("refused","action_bound")


def _sha(path):
    return sha256(path.read_bytes()).hexdigest()


def _decode(reg):
    from fractions import Fraction
    sign,n,d=reg
    num,den=(int("".join(map(str,x.tolist())),2) for x in (n,d))
    return str(Fraction(-num if sign else num,den))


def audit(model,rows,seed,stack):
    # Reference normalization is strictly outside rollout.
    from fractions import Fraction
    from audit_dmath_integer_router import load_backend
    from certified_learned_syntax import build
    from expression_eval import Unsupported
    from portable_optimizer import public_model
    from train_four_op_register import Gate4
    from vm_math_affine_neural_expression import normal_form,parser_for

    sy=parser_for(7 if seed==37 else 23)
    backend=load_backend(stack,seed)
    ar=Gate4().eval()
    ar.load_state_dict(public_model(stack/f"neural-four-op-register-v1-{seed}-step380.npz")[0])
    routes=ar.compiled()

    def independent_step(op,a,b):
        if op in (0,1):
            return tuple(a[k]+b[k] if op==0 else a[k]-b[k] for k in range(3))
        if op==3:
            if any(b[1:]):
                raise ValueError("variable_denominator")
            if not b[0]:
                raise ValueError("division_by_zero")
            return tuple(x/b[0] for x in a)
        out=[Fraction(0)]*5
        for i,x in enumerate(a):
            for j,y in enumerate(b):
                out[i+j]+=x*y
        if any(out[3:]):
            raise ValueError("degree_overflow")
        return tuple(out[:3])

    result=[]
    for row in rows:
        x=row["expression"]
        try:
            g=graph(build(normal_form(x,variable=True),*sy,max_len=110))
        except (Unsupported,ValueError) as e:
            g=[]
            got=dict(status="refused",reason=str(e),coefficients=None,actions=[],alu_calls=0,visited_nodes=0)
        else:
            # Same deterministic unseen addresses for both arms and all seeds.
            sid=int.from_bytes(sha256((row["id"]+"\0"+x).encode()).digest()[:8],"little")
            got=rollout(model,g,backend,routes,sid)
        ref={i:(Fraction(0 if v==31 else v),Fraction(v==31),Fraction(0))
             for i,(op,_,_,v) in enumerate(g) if op<0}
        count=0
        for x in got["actions"]:
            got_value=x["coefficients"]
            if got_value is not None:
                x["coefficients"]=[_decode(z) for z in got_value]
            i=x["node"];op,a,b=x["op"],x["left"],x["right"]
            if i in ref or (op,a,b)!=g[i][:3] or a not in ref or b not in ref:
                x["independently_verified"]=False
                continue
            try:
                want=independent_step(op,ref[a],ref[b])
            except ValueError as e:
                exact=(got_value is None and got["reason"]==str(e))
            else:
                exact=(x["coefficients"]==list(map(str,want)))
                if exact:
                    ref[i]=want
            x["independently_verified"]=exact
            count+=int(exact)
        if got["coefficients"] is not None:
            got["coefficients"]=[_decode(z) for z in got["coefficients"]]
        target=row["status"]
        expected=[str(Fraction(z)) for z in row["coefficients"]] if target=="ok" else None
        accepted=(count==len(got["actions"]) and got["status"]==target and got["coefficients"]==expected and
                  (target=="ok" or row.get("reason")==got["reason"]))
        result.append(dict(id=row["id"],pair=row.get("pair",row["id"]),target=target,exact=accepted,
                           verified_actions=count,**got))
    groups={}
    for r in result:
        groups.setdefault(r["pair"],[]).append(r)
    valid_groups=[g for g in groups.values() if all(x["target"]=="ok" for x in g) and len(g)>1]
    invalid=[x for x in result if x["target"]=="refused"]
    return dict(valid_pairs=sum(all(x["exact"] for x in g) for g in valid_groups),
                valid_pair_total=len(valid_groups), correct_refusals=sum(x["exact"] for x in invalid),
                expected_refusals=len(invalid), rows=result,exact=sum(r["exact"] for r in result),total=len(result),
                pairs=sum(all(y["exact"] for y in x) for x in groups.values()),pair_total=len(groups),
                false_accepts=sum(r["target"]=="refused" and r["status"]=="ok" for r in result),
                verified_actions=sum(r["verified_actions"] for r in result),
                total_actions=sum(len(r["actions"]) for r in result),
                pointer_or_opcode_failures=sum(r["reason"]=="pointer_or_opcode_mismatch" for r in result),
                total_alu_calls=sum(r["alu_calls"] for r in result))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",required=True,type=Path)
    p.add_argument("--fixture-sha256",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=("local","recurrent"),required=True)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--stack",type=Path,default=Path(__file__).resolve().parent/"checkpoints")
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=450 or _sha(a.fixture)!=a.fixture_sha256:
        p.error("fixture digest or fit bound")
    envelope=json.loads(a.fixture.read_text())
    rows=envelope["rows"] if isinstance(envelope,dict) else envelope
    if (not isinstance(rows,list) or not 1<=len(rows)<=128 or len({r["id"] for r in rows})!=len(rows)
            or any(r["status"] not in ("ok","refused") or (r["status"]=="refused" and not r.get("reason"))
                   or (r["status"]=="ok" and len(r["coefficients"])!=3) for r in rows)):
        p.error("invalid sealed evaluation rows")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    model=Compiler(a.arm)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"checkpoint.pt"
    meta=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,fixture_sha256=a.fixture_sha256,
              protocol_sha256=_sha(Path(__file__)),parameters=sum(z.numel() for z in model.parameters()),
              batch=24,threads=1,fit_depth=[1,2,3])
    history=[]
    start_step=0
    if checkpoint.exists() != a.resume:
        p.error("checkpoint exists without explicit resume, or resume checkpoint is missing")
    if a.resume:
        z=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if z["contract"]!=meta or type(z["step"]) is not int or not 1<=z["step"]<=a.steps:
            p.error("checkpoint contract does not match the requested run")
        start_step=z["step"]
        history=z["history"]
        model.load_state_dict(z["model"],strict=True)
        opt.load_state_dict(z["optimizer"])
    t,cpu=perf_counter(),process_time()
    pool=training_pool(a.seed)
    for step in range(start_step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([705117,a.seed,step]))
        value=loss(model,[pool[i] for i in rng.integers(0,len(pool),24)])
        opt.zero_grad(set_to_none=True)
        value.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%50==0 or step==a.steps:
            history.append(dict(step=step,loss=float(value.detach())))
            save(checkpoint,dict(step=step,contract=meta,history=history,
                                 model=model.state_dict(),optimizer=opt.state_dict()))
    fit_wall,fit_cpu=perf_counter()-t,process_time()-cpu
    restored=torch.load(checkpoint,map_location="cpu",weights_only=True)
    if (restored["contract"]!=meta or restored["step"]!=a.steps
            or not all(torch.equal(restored["model"][k],v) for k,v in model.state_dict().items())
            or len(restored["optimizer"]["state"])!=len(opt.state_dict()["state"])):
        raise RuntimeError("checkpoint readback does not match completed training")
    weights=a.out/"weights.npz"
    with weights.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(meta,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    weights.with_suffix(".tmp").replace(weights)
    t,cpu=perf_counter(),process_time()
    result=audit(model.eval(),rows,a.seed,a.stack)
    audit_cpu=process_time()-cpu
    output=dict(config=meta,history=history,resume_start_step=start_step,checkpoint_verified=True,
                cpu_seconds=fit_cpu+audit_cpu,fit_wall_seconds=fit_wall,fit_cpu_seconds=fit_cpu,
                audit_wall_seconds=perf_counter()-t,audit_cpu_seconds=audit_cpu,
                checkpoint_sha256=_sha(checkpoint),weights_sha256=_sha(weights),results=result)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    print(json.dumps({k:v for k,v in output.items() if k!="results"}|{"results":{k:v for k,v in result.items() if k!="rows"}}))


if __name__=="__main__":
    main()
