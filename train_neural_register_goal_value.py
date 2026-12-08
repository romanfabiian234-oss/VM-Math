"""Learn a register-goal successor value model, with an explicit STOP score."""

import argparse
from collections import Counter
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
from train_neural_register_goal import (
    ARMS, REGS, VALUE_CAP, _integer, _normalize_actions, _raw_teacher, encode_inputs,
)


SCHEMA="vm-register-goal-successor-value-v2"
D=20
CTX=2*D+4
BATCH=32
STOP_WEIGHT=.25
DEEP_POOL_PARENTS=128
DEEP_STRATUM_QUOTA=8


def _state(values):
    if (not isinstance(values,(tuple,list,np.ndarray)) or len(values)!=REGS
            or any(not _integer(x) or not -VALUE_CAP<=x<=VALUE_CAP for x in values)):
        raise ValueError("invalid bounded successor register tape")
    return tuple(map(int,values))


def encode_successors(state,menu,goal,successors):
    """Use already-observed successors, never evaluate an operation in scoring."""
    current=_state(state)
    # Reuse the v1 typed-menu validator, but independently admit 1..3
    # setpoints here. Every admitted goal slot participates in the pool.
    _,typed=encode_inputs(current,menu,[(0,0)])
    if not isinstance(goal,(tuple,list)) or not 1<=len(goal)<=3:
        raise ValueError("expected one to three register setpoints")
    if not isinstance(successors,(tuple,list)) or len(successors)!=len(menu):
        raise ValueError("one observed successor or None is needed per menu item")
    future=[]
    for move,value in zip(typed,successors,strict=True):
        if value is None:
            future.append(None)
            continue
        after=_state(value)
        dst=int(move[1])
        if after[dst]==current[dst] or any(after[j]!=current[j] for j in range(REGS) if j!=dst):
            raise ValueError("observed successor is not a single destination write")
        future.append(after)
    aim=np.zeros(REGS,dtype=np.int64)
    constrained=np.zeros(REGS,dtype=bool)
    for pair in goal:
        if (not isinstance(pair,(tuple,list)) or len(pair)!=2 or not _integer(pair[0])
                or not 0<=pair[0]<REGS or constrained[pair[0]]
                or not _integer(pair[1]) or not -VALUE_CAP<=pair[1]<=VALUE_CAP):
            raise ValueError("invalid or duplicate successor goal setpoint")
        i,v=pair
        aim[i]=v
        constrained[i]=True
    return current,typed,aim,constrained,future


def collate(rows):
    b=len(rows)
    n=max(len(x[1]) for x in rows)
    states=np.zeros((b,n+1,REGS),dtype=np.float32)
    plans=np.zeros((b,n,4),dtype=np.int64)
    live=np.zeros((b,n),dtype=bool)
    legal=np.zeros((b,n),dtype=bool)
    target=np.zeros((b,REGS),dtype=np.float32)
    flags=np.zeros((b,REGS),dtype=bool)
    gold=np.zeros((b,n+1),dtype=bool)
    for i,z in enumerate(rows):
        current,typed,aim,constrained,future=z[:5]
        count=len(typed)
        states[i]=current
        plans[i,:count]=typed
        live[i,:count]=True
        target[i],flags[i]=aim,constrained
        for k,v in enumerate(future):
            if v is not None:
                states[i,k+1]=v
                legal[i,k]=True
        if len(z)>5:
            for k in z[5]:
                j=n if k==count else k
                if k<count and not legal[i,k]:
                    raise ValueError("oracle gold move is invalid in observed successors")
                gold[i,j]=True
    return tuple(torch.from_numpy(z) for z in (states,plans,live,legal,target,flags,gold))


class SuccessorPolicy(nn.Module):
    """Position-free register messages over the common typed action menu."""

    def __init__(self):
        super().__init__()
        self.reg=nn.Sequential(nn.Linear(8,D),nn.Tanh(),nn.Linear(D,D))
        self.op=nn.Embedding(2,4)
        self.message=nn.Sequential(nn.Linear(D*4+4,D),nn.Tanh(),nn.Linear(D,D))
        self.update=nn.Sequential(nn.Linear(D*3,D),nn.Tanh(),nn.Linear(D,D))
        self.value=nn.Sequential(nn.Linear(CTX,D*2),nn.Tanh(),nn.Linear(D*2,1))
        self.delta=nn.Sequential(nn.Linear(2*CTX+6,D),nn.Tanh(),nn.Linear(D,1))
        self.stop=nn.Sequential(nn.Linear(CTX,D),nn.Tanh(),nn.Linear(D,1))

    def forward(self,states,menu,live,legal,target,flags):
        # Residuals compare only visible current/observed registers against the
        # given setpoints. Their presence does not force a candidate or STOP.
        mark=flags[:,None].to(states.dtype)
        count=mark.sum(-1,keepdim=True).clamp_min(1)
        residue=(states-target[:,None])*mark/VALUE_CAP
        x=states/VALUE_CAP
        z=self.reg(torch.stack((x,x.abs(),(x<0).to(x.dtype),
                                (target[:,None]*mark/VALUE_CAP).expand_as(x),
                                mark.expand_as(x),residue,residue.abs(),residue.square()),dim=-1))
        op,dst,l,r=menu.unbind(-1)
        b,s,_,d=z.shape
        valid=live[:,None,:,None].to(x.dtype)
        bid=torch.arange(b,device=z.device)[:,None,None]
        sid=torch.arange(s,device=z.device)[None,:,None]
        a,c,dd=(z[bid,sid,j[:,None,:]] for j in (l,r,dst))
        ox=self.op(op)
        msg=self.message(torch.cat((a+c,(a-c).abs(),(a-c)*(op==1)[:,None,:,None],
                                    dd,ox[:,None].expand(-1,s,-1,-1)),dim=-1))*valid

        def scatter(index,msg0):
            ij=index[:,None,:,None].expand(-1,s,-1,d)
            return torch.zeros_like(z).scatter_add(2,ij,msg0)
        writes=scatter(dst,msg)
        reads=(scatter(l,msg)+scatter(r,msg))*.5
        n=live.sum(-1).clamp_min(1)[:,None,None,None]
        z=z+self.update(torch.cat((z,writes/n,reads/n),dim=-1))
        goal_pool=(z*mark.unsqueeze(-1)).sum(2)/count
        mean=z.mean(2)
        absolute=residue.abs()
        numeric=torch.stack((residue.sum(-1)/count.squeeze(-1),absolute.sum(-1)/count.squeeze(-1),
                             absolute.amax(-1),residue.square().sum(-1)/count.squeeze(-1)),dim=-1)
        context=torch.cat((goal_pool,mean,numeric),dim=-1)
        current,future=context[:,0],context[:,1:]
        value=self.value(context).squeeze(-1)
        i=torch.arange(b,device=z.device)[:,None]
        signposts=torch.stack((flags[i,dst].to(x.dtype),(l==r).to(x.dtype)),dim=-1)
        delta=self.delta(torch.cat((future,future-current[:,None],ox,signposts),dim=-1)).squeeze(-1)
        proposed=(value[:,1:]+delta).masked_fill(~legal,-1e4)
        stop=value[:,:1]+self.stop(current)
        return torch.cat((proposed,stop),dim=-1)


def load_policy(path):
    state,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid goal successor policy checkpoint")
    model=SuccessorPolicy()
    model.load_state_dict(state,strict=True)
    return model.eval(),cfg


@torch.inference_mode()
def score_successors(model,state,menu,goal,successors):
    """Return one score per observed menu slot, then a separately learned STOP."""
    x=encode_successors(state,menu,goal,successors)
    b=collate([x])
    dev=model.op.weight.device
    return model(*(v.to(dev) for v in b[:-1]))[0].tolist()


def _all_train_successors(state,menu):
    # Offline only: labels/tapes are derived from verified generated short
    # paths; the runtime must obtain tape writes using the learned ALU.
    out=[]
    for op,dst,left,right in menu:
        val=state[left]+state[right] if op=="+" else state[left]-state[right]
        if val==state[dst] or not -VALUE_CAP<=val<=VALUE_CAP:
            out.append(None)
        else:
            z=list(state);z[dst]=val;out.append(z)
    return out


def _sha(x):
    return sha256(x).hexdigest()


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()



def _verify_deep_teacher(raw,seed,parents):
    """Independent one-write checks over repurposed generated training rows."""
    from vm_register_goal_training import teach_states

    pairs={}
    ids=set()
    prefix=f"register-goal-dev-{seed}-"
    for row in raw:
        if not row["parent"].startswith(prefix) or row["id"] in ids:
            raise ValueError("unexpected source ID in the deep TRAIN cohort")
        ids.add(row["id"])
        pairs.setdefault(row["parent"],[]).append(row)
    if len(pairs)!=parents or any(len(z)!=2 for z in pairs.values()):
        raise ValueError("deep curriculum requires both siblings per parent")
    output=[]
    for left,right in pairs.values():
        if (left["initial"]!=right["initial"] or left["menu"]!=right["menu"]
                or left["goal"]==right["goal"]):
            raise ValueError("deep training peers do not share physical inventory")
        for row,other in ((left,right),(right,left)):
            if row["cap"] not in (4,5):
                raise ValueError("deep curriculum source outside registered depth")
            states=teach_states(row)
            if (not states or states[0]["state"]!=row["initial"] or states[0]["remaining"]!=row["cap"]
                    or ("teaching" in row and states!=row["teaching"])):
                raise ValueError("deep training teacher differs from recomputed policy")
            for z in states:
                state=z["state"]
                terminal=all(state[i]==v for i,v in row["goal"])
                if type(z["remaining"]) is not int or not 0<=z["remaining"]<=row["cap"] or terminal!=(z["remaining"]==0):
                    raise ValueError("inconsistent deep curriculum terminal")
                actions=_normalize_actions(z["actions"],len(row["menu"]),terminal)
                observed=_all_train_successors(state,row["menu"])
                if terminal:
                    if z["next_states"]:
                        raise ValueError("terminal deep state has successor labels")
                else:
                    if len(actions)!=len(z["next_states"]) or len(actions)!=len(z["actions"]):
                        raise ValueError("invalid deep shortest-action set")
                    for j,nxt in zip(z["actions"],z["next_states"],strict=True):
                        if observed[j]!=nxt:
                            raise ValueError("deep teacher contradicted typed arithmetic")
                output.append(dict(id=row["id"],parent=row["parent"],state=state,menu=row["menu"],
                                   goal=row["goal"],peer_goal=other["goal"],actions=actions,
                                   remaining=z["remaining"]))
    return output


def _public_key(row):
    # Public source/menu/goal only (no author witness or expected answer).
    return _sha(_json([row["initial"],row["menu"],sorted(row["goal"])]))



def _admit_deep_pool(pool,seed):
    """First eight fully in-bound sibling DAGs per family×depth (no relabeling)."""
    from vm_register_goal_training import FAMILIES

    grouped={}
    ids=set()
    prefix=f"register-goal-dev-{seed}-"
    for row in pool:
        if not row["parent"].startswith(prefix) or row["id"] in ids:
            raise ValueError("unexpected deep candidate ID")
        ids.add(row["id"])
        grouped.setdefault(row["parent"],[]).append(row)
    if len(grouped)!=DEEP_POOL_PARENTS:
        raise ValueError("incomplete deterministic deep admission pool")
    strata={(family,depth):dict(pool=0,admitted=0,outside_bound=0,eligible_reserve=0)
            for family in FAMILIES for depth in (4,5)}
    picked=[]
    entered=[]
    excluded=[]
    admitted_peaks=[]
    for parent,(a,*peers) in grouped.items():
        if len(peers)!=1:
            raise ValueError("deep candidate lost a sibling")
        b=peers[0]
        key=(a["family"],a["cap"])
        if (key not in strata or key!=(b["family"],b["cap"]) or a["initial"]!=b["initial"]
                or a["menu"]!=b["menu"] or a["goal"]==b["goal"]):
            raise ValueError("malformed deep candidate pair")
        info=strata[key]
        info["pool"]+=1
        peak=0
        bad=set()

        def visit(values,kind,length):
            nonlocal peak
            if not isinstance(values,(list,tuple)) or len(values)!=length or any(not _integer(v) for v in values):
                raise ValueError("malformed deep candidate tape")
            high=max(abs(v) for v in values)
            peak=max(peak,high)
            if high>VALUE_CAP:
                bad.add(kind)

        for row in (a,b):
            visit(row["initial"],"initial",REGS)
            visit([v for _,v in row["goal"]],"setpoint",len(row["goal"]))
            if not row.get("teaching"):
                raise ValueError("missing deep candidate teacher DAG")
            for state in row["teaching"]:
                visit(state["state"],"teacher_state",REGS)
                for nxt in state["next_states"]:
                    visit(nxt,"teacher_successor",REGS)
        if bad:
            info["outside_bound"]+=1
            excluded.append(dict(parent=parent,family=key[0],depth=key[1],peak_abs=peak,kinds=sorted(bad)))
        elif info["admitted"]==DEEP_STRATUM_QUOTA:
            info["eligible_reserve"]+=1
        else:
            info["admitted"]+=1
            picked.extend((a,b))
            entered.append(parent)
            admitted_peaks.append(peak)
    if len(strata)!=8 or any(z["admitted"]!=DEEP_STRATUM_QUOTA for z in strata.values()):
        raise ValueError("deep candidate pool lacked a full in-bound stratum")
    return picked,dict(pool_parents=len(grouped),value_cap=VALUE_CAP,
                       outside_bound_parents=len(excluded),
                       eligible_reserve_parents=sum(z["eligible_reserve"] for z in strata.values()),
                       admitted_parents=len(entered),admitted_max_abs=max(admitted_peaks),
                       strata={f"{family}:{depth}":z for (family,depth),z in strata.items()},
                       admitted_parent_ids=entered,excluded=excluded,
                       pool_fingerprint_sha256=_sha(_json([_public_key(r) for r in pool])))


def _curriculum(a):
    if a.curriculum=="short":
        raw,teacher=_raw_teacher(a.seed,a.parents)
        return raw,teacher,None
    if a.curriculum!="mixed-depth" or a.parents!=128:
        raise ValueError("mixed-depth curriculum is exactly 128 TRAIN parents")
    from vm_register_goal_training import development_rows
    short,shallow=_raw_teacher(a.seed,64)
    deep_seed=9000+a.seed
    pool=development_rows(deep_seed,parents=DEEP_POOL_PARENTS)
    long,admission=_admit_deep_pool(pool,deep_seed)
    deep=_verify_deep_teacher(long,deep_seed,64)
    if ({r["parent"] for r in short}&{r["parent"] for r in long}
            or {_public_key(r) for r in short}&{_public_key(r) for r in long}
            or any(r["cap"] not in (2,3) for r in short)):
        raise ValueError("mixed-depth source cohorts overlap or fail depth envelope")
    cohorts={}
    for kind,raw,teach in (("short",short,shallow),("deep",long,deep)):
        terminal=sum(x["actions"]==(len(x["menu"]),) for x in teach)
        cohorts[kind]=dict(seed=a.seed if kind=="short" else deep_seed,parents=64,rows=len(raw),
                           shortest_depth_rows={str(k):v for k,v in sorted(Counter(x["cap"] for x in raw).items())},
                           teacher_states=len(teach),terminal_states=terminal,
                           nonterminal_states=len(teach)-terminal,
                           subgoal_multi_action=sum(len(x["actions"])>1 for x in teach),
                           public_fingerprint_sha256=_sha(_json(sorted(_public_key(r) for r in raw))))
    cohorts["deep"]["admission"]=admission
    return short+long,shallow+deep,cohorts


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t,c=perf_counter(),process_time()
    raw,teacher,cohorts=_curriculum(a)
    chosen="goal" if a.arm=="full" else "peer_goal"
    rows=[]
    index={}
    tape=[]
    for i,z in enumerate(teacher):
        observed=_all_train_successors(z["state"],z["menu"])
        tape.append(observed)
        rows.append((*encode_successors(z["state"],z["menu"],z[chosen],observed),z["actions"]))
        index.setdefault(z["id"],[]).append(i)
    bins=list(index.values())

    def draw(j):
        rng=np.random.default_rng(np.random.SeedSequence([951726,a.seed,j]))
        return [int(rng.choice(bins[k])) for k in rng.integers(0,len(bins),BATCH)]

    order=sha256()
    for j in range(1,a.steps+1):
        order.update(np.asarray(draw(j),dtype="<i8").tobytes())
    torch.manual_seed(a.seed)
    model=SuccessorPolicy()
    stats=dict(rows=len(raw),parents=a.parents,teacher_states=len(rows),
               successor_writes=sum(sum(x is not None for x in item) for item in tape),
               multi_action=sum(len(z["actions"])>1 for z in teacher),
               terminal=sum(z["actions"]==(len(z["menu"]),) for z in teacher))
    if cohorts is not None:
        stats["depth_cohorts"]=cohorts
        stats["scored_dev_seed_excluded"]=500+a.seed
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,lr=.004,curriculum=a.curriculum,
             batch_size=BATCH,weight_decay=.01,conditioning=chosen,coverage=stats,
             stop_weight=STOP_WEIGHT,stop_gate_logit=0.,max_input_setpoints=3,
             data_sha256=_sha(_json(raw)),teacher_sha256=_sha(_json(teacher)),tape_sha256=_sha(_json(tape)),
             input_sha256=_sha(_json([z[chosen] for z in teacher])),
             order_sha256=order.hexdigest(),code_sha256=_sha(Path(__file__).read_bytes()),
             generator_sha256=_sha(Path(__file__).with_name("vm_register_goal_training.py").read_bytes()),
             verifier_sha256=_sha(Path(__file__).with_name("train_neural_register_goal.py").read_bytes()),
             initial_sha256=_sha(b"".join(v.detach().numpy().tobytes() for v in model.state_dict().values())),
             parameters=sum(p.numel() for p in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    cp=a.out/"resume.pt"
    if a.resume:
        z=torch.load(cp,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed successor fit contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,h=z["step"],z["history"]
    else:
        if cp.exists():
            raise FileExistsError(cp)
        old,h=0,[]
    prior_c=sum(x["segment_cpu"] for x in h)
    prior_t=sum(x["segment_wall"] for x in h)
    last_c,last_t=c,t
    for j in range(old+1,a.steps+1):
        b=collate([rows[k] for k in draw(j)])
        y=model(*b[:-1])
        pointer=(y.logsumexp(-1)-y.masked_fill(~b[-1],-1e4).logsumexp(-1)).mean()
        stop=F.binary_cross_entropy_with_logits(y[:,-1],b[-1][:,-1].to(y.dtype))
        loss=pointer+STOP_WEIGHT*stop
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%75==0 or j==a.steps:
            cc,tt=process_time(),perf_counter()
            exact=int(b[-1].gather(1,y.argmax(-1,keepdim=True)).sum())
            h.append(dict(step=j,loss=float(loss.detach()),pointer_loss=float(pointer.detach()),
                          stop_loss=float(stop.detach()),exact=exact,count=len(y),
                          stop_exact=int(((y[:,-1]>=0)==b[-1][:,-1]).sum()),
                          segment_cpu=cc-last_c,segment_wall=tt-last_t))
            save(cp,dict(step=j,model=model.state_dict(),optimizer=opt.state_dict(),history=h,contract=cfg))
            print(json.dumps(h[-1],allow_nan=False),flush=True)
            last_c,last_t=cc,tt
    p=a.out/"weights.npz"
    with p.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    p.with_suffix(".tmp").replace(p)
    out=dict(config=cfg,results=stats,steps=a.steps,starting_step=old,history=h,weights_sha256=_sha(p.read_bytes()),
             cpu_seconds=prior_c+process_time()-c,wall_seconds=prior_t+perf_counter()-t,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(out,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--steps",type=int,default=350)
    p.add_argument("--parents",type=int,default=128)
    p.add_argument("--curriculum",choices=("short","mixed-depth"),default="short")
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=350 or not 8<=a.parents<=300:p.error("bounded successor-value fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
