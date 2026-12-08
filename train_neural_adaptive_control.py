"""Small learned signed bit relation router for adaptive program branches."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from portable_optimizer import public_model


SCHEMA="vm-adaptive-branch-router-v1"
ARMS=("full","swapped")
KINDS=("LT","LE","EQ")
RELATIONS=("LT","EQ","GT")
MAX_BITS=32
WIDTH_HIDDEN=16
PREFIX_WEIGHT=.5
BATCH=64
SALT=b"vm-branch-operand-swap-v1\0"


def _kind(x):
    if not isinstance(x,str) or x.upper() not in KINDS:
        raise ValueError("unsupported relation kind")
    return x.upper()


def _criterion(relation,kind):
    return relation==0 if kind=="LT" else relation!=2 if kind=="LE" else relation==1


def _bit_operand(obj):
    if not isinstance(obj,(tuple,list)) or len(obj)!=2:
        raise ValueError("expected (sign, MSB-first magnitude bits)")
    sign,x=obj
    bits=np.asarray(x)
    if (not isinstance(sign,(int,np.integer,bool,np.bool_)) or sign not in (0,1)
            or bits.ndim!=1 or not 1<=len(bits)<=MAX_BITS or bits.dtype.kind not in "biu"
            or np.any((bits!=0)&(bits!=1))):
        raise ValueError("invalid encoded branch operand")
    return int(sign and bits.any()),bits.astype(np.uint8,copy=False)


def _swap(a,b):
    """Type-blind, stable across leading-zero padding and reversal of input IDs."""
    def bytes_for(x):
        sign,bits=x
        nz=np.flatnonzero(bits)
        raw=bits[nz[0]:] if len(nz) else bits[-1:]
        return bytes((sign,len(raw)))+raw.tobytes()
    x,y=sorted((bytes_for(a),bytes_for(b)))
    return bool(sha256(SALT+x+y).digest()[0]&1)


class BranchRouter(nn.Module):
    """Learn unsigned recurrence and a signed relation readout from bit columns."""
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError("unknown branch-router arm")
        self.arm=arm
        self.scan=nn.Sequential(nn.Linear(7,WIDTH_HIDDEN),nn.Tanh(),nn.Linear(WIDTH_HIDDEN,3))
        self.signed=nn.Sequential(nn.Linear(5,WIDTH_HIDDEN),nn.Tanh(),nn.Linear(WIDTH_HIDDEN,3))

    def forward(self,left,right,signs,swaps,*,prefix=False):
        if (left.ndim!=2 or left.shape!=right.shape or not 1<=left.shape[1]<=MAX_BITS
                or signs.shape!=(len(left),2) or swaps.shape!=(len(left),)):
            raise ValueError("inconsistent signed word tensors")
        if self.arm=="swapped":
            # Permute exactly the paired inputs. No candidate, label or
            # choice kind enters this bit; latent targets stay original.
            mask=swaps[:,None]
            left,right=torch.where(mask,right,left),torch.where(mask,left,right)
            signs=torch.where(mask,signs.flip(-1),signs)
        dtype=self.scan[0].weight.dtype
        bit_pair=F.one_hot(2*left+right,4).to(dtype)
        state=bit_pair.new_zeros((len(left),3))
        state[:,1]=1.  # Two empty prefixes are structurally equal.
        history=[]
        for j in range(left.shape[1]):
            logits=self.scan(torch.cat((state,bit_pair[:,j]),dim=-1))
            state=logits.softmax(-1)
            if prefix:
                history.append(logits)
        relation=self.signed(torch.cat((state,signs.to(dtype)),dim=-1))
        return (relation,torch.stack(history,dim=1)) if prefix else relation


def _words(pairs):
    n=max(len(z[1]) for pair in pairs for z in pair)
    left=np.zeros((len(pairs),n),dtype=np.int64)
    right=np.zeros((len(pairs),n),dtype=np.int64)
    signs=np.zeros((len(pairs),2),dtype=np.int64)
    swap=np.zeros(len(pairs),dtype=bool)
    for i,(a,b) in enumerate(pairs):
        signs[i]=(a[0],b[0])
        left[i,-len(a[1]):]=a[1];right[i,-len(b[1]):]=b[1]
        swap[i]=_swap(a,b)
    return tuple(torch.from_numpy(x) for x in (left,right,signs,swap))


def load_router(path):
    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("not a verified adaptive router checkpoint format")
    model=BranchRouter(cfg["arm"])
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def predict_relation(model,left,right):
    """Return the learned relation class; no host decode or comparison."""
    encoded=_words([(_bit_operand(left),_bit_operand(right))])
    target=model.scan[0].weight.device
    k=int(model(*(x.to(target) for x in encoded)).argmax(-1)[0])
    return RELATIONS[k]


def predict(model,left,right,kind):
    """Return one Python boolean based solely on predicted relation and kind."""
    relation=RELATIONS.index(predict_relation(model,left,right))
    return bool(_criterion(relation,_kind(kind)))


def _train_operand(v,width):
    if type(v) is not int or abs(v).bit_length()>width:
        raise ValueError("training operand outside declared signed width")
    return int(v<0),np.fromiter((int(x) for x in format(abs(v),f"0{width}b")),dtype=np.uint8,count=width)


def _data(seed,parents):
    from vm_adaptive_control_program_data import training_rows
    rows=training_rows(seed,parents=parents)
    if len({r["parent"] for r in rows})!=parents:
        raise ValueError("unexpected adaptive-control parent inventory")
    local=[]
    seen_kind=set()
    for r in rows:
        if r["status"]!="halted" or type(r["width"]) is not int or not 1<=r["width"]<=MAX_BITS:
            raise ValueError("invalid training trace contract")
        prog={p["address"]:p for p in r["program"]}
        for step in r["trace"]:
            p=prog[step["address"]]
            if "kind" not in p:
                if step.get("branch") is not None:
                    raise ValueError("branch label attached to nonbranch step")
                continue
            kind=_kind(p["kind"])
            one,two=(step["before"][p[k]] for k in ("left","right"))
            label=0 if one<two else 1 if one==two else 2
            if (type(step["branch"]) is not bool or step["branch"]!=_criterion(label,kind)
                    or step["next"]!=p["yes" if step["branch"] else "no"]):
                raise ValueError("offline branch trace failed independent predicate check")
            a,b=(_train_operand(v,r["width"]) for v in (one,two))
            local.append((a,b,label,kind,r["parent"]))
            seen_kind.add(kind)
    if not local or seen_kind!=set(KINDS):
        raise ValueError("missing branch supervision")
    return rows,local


def _batch(rows):
    pair=[(a,b) for a,b,_,_,_ in rows]
    x=_words(pair)
    left,right=x[:2]
    # Offline supervision only, from observed operand bit prefixes. No new
    # operand examples independent of the verified generator traces.
    place=torch.arange(left.shape[1]-1,-1,-1,dtype=torch.long)
    pre_l=(left<<place).cumsum(-1);pre_r=(right<<place).cumsum(-1)
    prefix=(pre_l>=pre_r).long()+(pre_l>pre_r).long()
    relation=torch.tensor([r[2] for r in rows],dtype=torch.long)
    return x,relation,prefix


def _hash(x):
    return sha256(x).hexdigest()


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    raw,rows=_data(a.seed,a.parents)
    def draw(j):
        return np.random.default_rng(np.random.SeedSequence([740591,a.seed,j])).integers(0,len(rows),BATCH)
    h0=sha256()
    for j in range(1,a.steps+1):
        h0.update(draw(j).astype("<i8",copy=False).tobytes())
    tensors,targets,prefixes=_batch(rows)
    torch.manual_seed(a.seed)
    model=BranchRouter(a.arm)
    coverage=dict(rows=len(raw),parents=a.parents,branch_steps=len(rows),max_fit_width=int(tensors[0].shape[1]),
                  relation_counts={k:int((targets==j).sum()) for j,k in enumerate(RELATIONS)},
                  kind_counts={k:sum(r[3]==k for r in rows) for k in KINDS},
                  swapped_keys=int(tensors[3].sum()))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.014,weight_decay=.01,prefix_weight=PREFIX_WEIGHT,coverage=coverage,
             data_sha256=_hash(_json(raw)),encoded_sha256=_hash(b"".join(x.numpy().tobytes() for x in (*tensors,targets,prefixes))),
             order_sha256=h0.hexdigest(),swap_salt_sha256=_hash(SALT),code_sha256=_hash(Path(__file__).read_bytes()),
             generator_sha256=_hash(Path(__file__).with_name("vm_adaptive_control_program_data.py").read_bytes()),
             initial_sha256=_hash(b"".join(z.detach().numpy().tobytes() for z in model.state_dict().values())),
             parameters=sum(x.numel() for x in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed adaptive router resume contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,h=z["step"],z["history"]
    else:
        if cp.exists():raise FileExistsError(cp)
        old,h=0,[]
    prior_cpu=sum(x["segment_cpu"] for x in h)
    prior_wall=sum(x["segment_wall"] for x in h)
    mark_cpu,mark_wall=cpu,wall
    for j in range(old+1,a.steps+1):
        k=draw(j)
        rel,pre=model(*(v[k] for v in tensors),prefix=True)
        signed=F.cross_entropy(rel,targets[k])
        prefix=F.cross_entropy(pre.reshape(-1,3),prefixes[k].flatten())
        loss=signed+PREFIX_WEIGHT*prefix
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%75==0 or j==a.steps:
            c,w=process_time(),perf_counter()
            h.append(dict(step=j,signed_loss=float(signed.detach()),prefix_loss=float(prefix.detach()),
                          exact=int((rel.argmax(-1)==targets[k]).sum()),count=len(rel),
                          segment_cpu=c-mark_cpu,segment_wall=w-mark_wall))
            save(cp,dict(step=j,contract=cfg,history=h,model=model.state_dict(),optimizer=opt.state_dict()))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            mark_cpu,mark_wall=c,w
    model.eval()
    with torch.inference_mode():
        predicted=torch.cat([model(*(x[off:off+256] for x in tensors)).argmax(-1)
                             for off in range(0,len(rows),256)]).tolist()
    stats=dict(coverage,training_relation_exact=sum(p==r[2] for p,r in zip(predicted,rows,strict=True)),
               training_branch_exact=sum(_criterion(p,r[3])==_criterion(r[2],r[3])
                                         for p,r in zip(predicted,rows,strict=True)))
    p=a.out/"weights.npz"
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    p.with_suffix(".tmp").replace(p)
    result=dict(config=cfg,results=stats,steps=a.steps,starting_step=old,history=h,
                weights_sha256=_hash(p.read_bytes()),cpu_seconds=prior_cpu+process_time()-cpu,
                wall_seconds=prior_wall+perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--parents",type=int,default=128)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650 or not 8<=a.parents<=300:p.error("bounded CPU trace fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
