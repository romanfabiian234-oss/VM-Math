"""Warm-started matched detour/easy root-state training for the successor policy."""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations,product
import json
from pathlib import Path
import resource
from time import perf_counter,process_time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from audit_neural_register_goal_detour_headroom import analyze
from learned_arithmetic_chain import save
from train_neural_register_goal_value import (
    SCHEMA, STOP_WEIGHT, VALUE_CAP, _all_train_successors, _curriculum,
    collate, encode_successors, load_policy,
)
from vm_register_goal_training import development_rows,teach_states


RECIPE="vm-register-goal-detour-matched-root-v1"
POOL=160
PER_DEPTH=8
COMMON_BATCH=24
FOCUS_BATCH=8


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(x):
    return sha256(x).hexdigest()


def public_signature(row):
    """Content hash independent of register renaming, action order and + symmetry."""
    s=row["initial"]
    a=sorted(s)
    groups=[[j for j,v in enumerate(s) if v==k] for k in dict.fromkeys(a)]
    best=None
    for blocks in product(*(permutations(g) for g in groups)):
        address={old:new for new,old in enumerate(j for block in blocks for j in block)}
        menu=[]
        for op,d,l,r in row["menu"]:
            x,y=address[l],address[r]
            if op=="+" and y<x:
                x,y=y,x
            menu.append((op,address[d],x,y))
        key=(tuple(sorted(menu)),tuple(sorted((address[j],v) for j,v in row["goal"])))
        if best is None or key<best:
            best=key
    return _sha(_json([a,best]))


def _bounded(row):
    tracks=row["teaching"]
    values=[row["initial"],[v for _,v in row["goal"]]]
    for z in tracks:
        values.append(z["state"])
        values.extend(z["next_states"])
    return bool(tracks) and all(type(v) is int and -VALUE_CAP<=v<=VALUE_CAP for r in values for v in r)


def _runtime_class(row,info):
    """Check that any claimed greedy trap also exists under the deployed bound."""
    obs=_all_train_successors(row["initial"],row["menu"])
    selected=set(row["optimal_actions"])
    if not selected or any(obs[i] is None for i in selected):
        raise ValueError("unadmitted shortest root write")
    def dist(s):
        return sum(abs(s[j]-v) for j,v in row["goal"])
    d=dist(row["initial"])
    best=max(d-dist(obs[i]) for i in selected)
    wrong=[d-dist(z) for i,z in enumerate(obs) if z is not None and i not in selected]
    alternative=max(wrong,default=None)
    if (info["hard"] and (best<0 or (alternative is not None and alternative>max(best,0)))):
        return "hard"
    if (info["easy"] and best>0 and (alternative is None or best>alternative)):
        return "easy"
    return None


def select_focus(seed,common_rows):
    """Selection uses only the new synthetic TRAIN pool, never a held answer."""
    focus_seed=12000+seed
    raw=development_rows(focus_seed,parents=POOL)
    base={public_signature(r) for r in common_rows}
    groups={}
    for r in raw:
        groups.setdefault(r["parent"],[]).append(r)
    if len(groups)!=POOL or len({r["id"] for r in raw})!=len(raw):
        raise ValueError("invalid detour training source inventory")
    before=Counter()
    used=set()
    candidates=[]
    strata={str(k):dict(pool=0,matched=0,selected=0) for k in (4,5)}
    for parent,pair in groups.items():
        if len(pair)!=2:
            raise ValueError("detour pool lost a sibling")
        a,b=pair
        if (a["initial"]!=b["initial"] or a["menu"]!=b["menu"] or a["cap"]!=b["cap"]
                or a["goal"]==b["goal"] or a["cap"] not in (4,5)):
            raise ValueError("detour focus siblings require common source/state/menu")
        cap=str(a["cap"])
        strata[cap]["pool"]+=1
        if not all(_bounded(r) for r in pair):
            before["outside_bound"]+=1
            continue
        content=[public_signature(r) for r in pair]
        if not set(content).isdisjoint(base|used) or len(set(content))!=2:
            before["content_overlap"]+=1
            continue
        ia,ib=(analyze(r) for r in pair)
        if ia["targets"]!=ib["targets"] or ia["repeat_class"]!=ib["repeat_class"]:
            before["unmatched_targets_or_repetition"]+=1
            continue
        cats=(_runtime_class(a,ia),_runtime_class(b,ib))
        if set(cats)!={"hard","easy"}:
            before["not_hard_easy_under_bound"]+=1
            continue
        strata[cap]["matched"]+=1
        if strata[cap]["selected"]>=PER_DEPTH:
            before["eligible_reserve"]+=1
            continue
        matched={k:r for k,r in zip(cats,pair,strict=True)}
        summary={k:i for k,i in zip(cats,(ia,ib),strict=True)}
        for r in matched.values():
            if teach_states(r)!=r["teaching"] or r["teaching"][0]["actions"]!=r["optimal_actions"]:
                raise ValueError("detour focus teacher changed")
        strata[cap]["selected"]+=1
        used.update(content)
        candidates.append(dict(parent=parent,depth=a["cap"],matched=matched,profiles=summary,
                               public_signatures={k:public_signature(r) for k,r in matched.items()}))
    proof=dict(gate=all(d["selected"]==PER_DEPTH for d in strata.values()),pool_seed=focus_seed,
               pool_parents=POOL,cap_bound=VALUE_CAP,minimum_per_depth=PER_DEPTH,strata=strata,
               excluded=dict(before),selected=len(candidates),focus_sha256=_sha(_json(candidates)),
               pool_sha256=_sha(_json(raw)),selection=[
                   {k:r[k] for k in ("parent","depth","profiles","public_signatures")} for r in candidates])
    return candidates,proof


def _encoded(state,menu,goal,good):
    seen=_all_train_successors(state,menu)
    if any(j<len(menu) and seen[j] is None for j in good):
        raise ValueError("unavailable optimal action in detour training")
    return (*encode_successors(state,menu,goal,seen),tuple(good))


def _write_result(path,obj):
    p=path.with_suffix(".tmp")
    p.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n")
    p.replace(path)


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    cpu,wall=process_time(),perf_counter()
    focus_arm="hard" if a.arm in ("hard","detour") else "easy"
    model,base=load_policy(a.weights)
    if (base.get("arm")!="full" or base.get("curriculum")!="mixed-depth"
            or base.get("seed")!=a.seed or base.get("recipe")==RECIPE):
        raise ValueError("expected the unmodified matching v3 mixed-depth full weights")
    common,teacher,_=_curriculum(SimpleNamespace(curriculum="mixed-depth",seed=a.seed,parents=128))
    common_data_sha=_sha(_json(common))
    teacher_sha=_sha(_json(teacher))
    if base.get("data_sha256")!=common_data_sha or base.get("teacher_sha256")!=teacher_sha:
        raise ValueError("current common TRAIN corpus does not match warm-start lineage")
    matches,admission=select_focus(a.seed,common)
    a.out.mkdir(parents=True,exist_ok=True)
    if not admission["gate"]:
        result=dict(status="blocked",reason="insufficient_matched_detour_parents",
                    config=dict(schema=SCHEMA,recipe=RECIPE,arm="full",focus_arm=focus_arm,seed=a.seed),
                    results=admission,weights_sha256=None,cpu_seconds=process_time()-cpu)
        _write_result(a.out/"result.json",result)
        return result
    regular=[]
    by_source={}
    for i,z in enumerate(teacher):
        regular.append(_encoded(z["state"],z["menu"],z["goal"],z["actions"]))
        by_source.setdefault(z["id"],[]).append(i)
    bins=list(by_source.values())
    focus=[]
    for p in matches:
        r=p["matched"][focus_arm]
        focus.append(_encoded(r["initial"],r["menu"],r["goal"],r["optimal_actions"]))

    def draw(j):
        rng=np.random.default_rng(np.random.SeedSequence([21132701,a.seed,j]))
        a0=[int(rng.choice(bins[i])) for i in rng.integers(0,len(bins),COMMON_BATCH)]
        a1=rng.integers(0,len(focus),FOCUS_BATCH).tolist()
        return a0,a1

    batch_hash=sha256()
    for j in range(1,a.steps+1):
        for idx in draw(j):
            batch_hash.update(np.asarray(idx,dtype="<i8").tobytes())
    cfg=dict(schema=SCHEMA,recipe=RECIPE,arm="full",focus_arm=focus_arm,seed=a.seed,steps=a.steps,
             curriculum="mixed-depth-detour-root",conditioning="true_goals",threads=a.threads,
             lr=.0018,weight_decay=.01,common_batch=COMMON_BATCH,focus_batch=FOCUS_BATCH,
             stop_weight=STOP_WEIGHT,stop_gate_logit=0.,max_input_setpoints=3,
             base_weights_sha256=_sha(a.weights.read_bytes()),base_config_sha256=_sha(_json(base)),
             common_data_sha256=common_data_sha,common_teacher_sha256=teacher_sha,
             focus_sha256=admission["focus_sha256"],focus_pool_sha256=admission["pool_sha256"],
             order_sha256=batch_hash.hexdigest(),initial_sha256=_sha(b"".join(
                 t.detach().numpy().tobytes() for t in model.state_dict().values())),
             sources={name:_sha(Path(__file__).with_name(name).read_bytes()) for name in (
                 Path(__file__).name,"train_neural_register_goal_value.py","vm_register_goal_training.py",
                 "audit_neural_register_goal_detour_headroom.py")},
             parameters=sum(t.numel() for t in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    checkpoint=a.out/"resume.pt"
    if a.resume:
        z=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if z["contract"]!=cfg or not 0<z["step"]<=a.steps:
            raise ValueError("changed warm-start successor fit contract")
        model.load_state_dict(z["model"]);opt.load_state_dict(z["optimizer"])
        old,history=z["step"],z["history"]
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        old,history=0,[]
    prior_cpu=sum(x["segment_cpu"] for x in history)
    prior_wall=sum(x["segment_wall"] for x in history)
    t0,c0=wall,cpu
    model.train()
    for j in range(old+1,a.steps+1):
        r,f=draw(j)
        b=collate([regular[i] for i in r]+[focus[i] for i in f])
        y=model(*b[:-1])
        pointer=(y.logsumexp(-1)-y.masked_fill(~b[-1],-1e4).logsumexp(-1)).mean()
        stop=F.binary_cross_entropy_with_logits(y[:,-1],b[-1][:,-1].to(y.dtype))
        loss=pointer+STOP_WEIGHT*stop
        opt.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if j%45==0 or j==a.steps:
            now_cpu,now_wall=process_time(),perf_counter()
            exact=b[-1].gather(1,y.argmax(-1,keepdim=True)).squeeze(1)
            history.append(dict(step=j,loss=float(loss.detach()),stop_loss=float(stop.detach()),
                                common_exact=int(exact[:COMMON_BATCH].sum()),focus_exact=int(exact[COMMON_BATCH:].sum()),
                                segment_cpu=now_cpu-c0,segment_wall=now_wall-t0))
            save(checkpoint,dict(step=j,model=model.state_dict(),optimizer=opt.state_dict(),history=history,contract=cfg))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
            c0,t0=now_cpu,now_wall
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    result=dict(status="fitted",config=cfg,results=admission,steps=a.steps,starting_step=old,history=history,
                weights_sha256=_sha(w.read_bytes()),cpu_seconds=prior_cpu+process_time()-cpu,
                wall_seconds=prior_wall+perf_counter()-wall,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
    _write_result(a.out/"result.json",result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=("detour","hard","easy"),required=True)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=180:
        p.error("bounded warm-start successor fit")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
