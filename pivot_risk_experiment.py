"""Train one-shot pivot ranking from actual counterfactual bounded executions."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch
from torch.nn import functional as F

from audit_adaptive_rational_input import load_stack
from audit_learned_scaled_gauss import packed
from learned_arithmetic_chain import save
from learned_scaled_gauss import gauss
from pivot_risk_certificate import verify
from pivot_risk_data import cases
from pivot_risk_model import FEATURE_DIM,PivotRisk,candidate_features,select_height,select_ranked
from portable_optimizer import public_model
from train_value_support_verifier import atom,document_hash

START_WIDTH=24
SCHEMA=1
VALID={"unique","infinite","none"}


def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()


def source_seal(data):
    return document_hash([(i,f,[[str(x) for x in row] for row in a]) for i,f,a in data])


def code_seal():
    return {f:sha(f) for f in (Path(__file__).name,"pivot_risk_data.py","pivot_risk_model.py",
        "pivot_risk_certificate.py","learned_scaled_gauss.py")}


def unit_first(eligible,unit):
    one=np.flatnonzero(unit);other=np.flatnonzero(eligible)
    return int(one[0]) if len(one) else int(other[0]) if len(other) else -1


def bit_height(bits):
    return int(np.max(np.where(bits,np.arange(bits.shape[-1],0,-1,dtype=np.int16),0),initial=0))


def completed_widths(z,original):
    """Historical footprints of completed, reduced register states, not ALU transients."""
    widths=[max(bit_height(original[1]),bit_height(original[2]))]
    for _,_,_,r in z["records"]:
        widths.append(max(bit_height(r[1]),bit_height(r[2])))
    return max(widths)


def prefix_seal(z,col):
    h=sha256()
    for k,action,i,q in z["records"]:
        if k>=col:break
        h.update(f"{k}/{action}/{i}/".encode())
        for v in q:h.update(v.tobytes())
    return h.hexdigest()


def admitted(rows,width):
    return all(max(abs(v.numerator).bit_length(),v.denominator.bit_length())<=width for x in rows for v in x)


def proposal(rows,engine):
    if not admitted(rows,START_WIDTH):return dict(status="input_bound",frontiers=[])
    a=packed(rows,START_WIDTH);fr=[]
    picks=[]
    def capture(e,u,col,s,n,d):
        indexes,xx=candidate_features(e,u,col,s,n,d);base=unit_first(e,u)
        if len(indexes)>=2:
            alt=select_height(e,u,col,s,n,d)
            variation=float(np.max(np.ptp(xx,axis=0),initial=0))
            if not np.isfinite(variation):raise ValueError("invalid features")
            pref=tuple(picks)
            candidates=list(dict.fromkeys([base,alt,*map(int,indexes)]))[:4]
            xr={int(y):p.tolist() for y,p in zip(indexes,xx)}
            fr.append(dict(col=col,pre=pref,unit=base,height=alt,variation=variation,
                           rows=candidates,input_features={y:xr[y] for y in candidates}))
        picks.append(base);return base
    base=gauss(*a,*engine,unit_first,state_select=capture)
    # Pick frontiers solely by observed feature variation and baseline
    # disagreement (never examine branch outcomes before choosing probes).
    ordered=sorted(fr,key=lambda z:(z["unit"]==z["height"],-z["variation"],z["col"]))
    chosen=ordered[:2];frontiers=[]
    for z in chosen:
        col=z["col"];pre=z.pop("pre");r=[];bad=[]
        bs=prefix_seal(base,col)
        bb=verify(a,base)
        for pick in z["rows"]:
            # Unit continuation already ran; reuse exact result once.
            arg=base if pick==z["unit"] else gauss(*a,*engine,unit_first,pivot_prefix=pre+(pick,))
            if arg["pivots"][:col+1]!=list(enumerate(pre+(pick,))) or prefix_seal(arg,col)!=bs:
                raise ValueError("branch escaped its certified frontier")
            cert=bb if pick==z["unit"] else verify(a,arg)
            if arg["status"] not in VALID and arg["status"]!="overflow" or not cert["ok"]:
                bad.append(dict(row=pick,status=str(arg["status"]),diagnostic=str(cert.get("diagnostic",""))[:180]))
                continue
            ok=int(arg["status"] in VALID)
            quality=dict(completed=ok,peak_bits=completed_widths(arg,a),calls=int(arg["calls"]))
            r.append(dict(row=pick,features=z["input_features"][pick],
                          status=str(arg["status"]),**quality))
        z.pop("input_features")
        frontiers.append(dict(**z,prefix_digest=bs,branches=r,excluded=bad))
    return dict(status=str(base["status"]),frontiers=frontiers)


def labels(a):
    cases0=cases("train")
    q=cases0[a.lo:a.hi]
    if not q or not 0<=a.lo<a.hi<=len(cases0):raise ValueError("invalid labels shard")
    _,b,ar,*_=load_stack(a.stack,a.seed)
    cfg=dict(schema=SCHEMA,seed=a.seed,lo=a.lo,hi=a.hi,train_seal=source_seal(cases0),code=code_seal(),width=START_WIDTH)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"progress.json";done=[]
    if a.resume:
        z=json.loads(cp.read_text())
        if z["config"]!=cfg:raise ValueError("label resume mismatch")
        done=z["records"]
        if len(done)>len(q) or [z["id"] for z in done]!=[r[0] for r in q[:len(done)]]:raise ValueError("label resume order mismatch")
    elif cp.exists():raise FileExistsError(cp)
    c=process_time();t=perf_counter()
    for idx,f,m in q[len(done):]:
        z=proposal(m,(b,ar))
        done.append(dict(id=idx,family=f,**z))
        atom(cp,dict(config=cfg,records=done))
        print(json.dumps({"id":idx,"base":z["status"],"frontiers":len(z["frontiers"])}),flush=True)
    atoms=[z for d in done for z in d["frontiers"]]
    obs=dict(frontiers=len(atoms),branches=sum(len(z["branches"]) for z in atoms),
        excluded=sum(len(z["excluded"]) for z in atoms),
        completion_disagreements=sum(len({b["completed"] for b in q["branches"]})>1 for q in atoms))
    atom(a.out/"result.json",dict(config=cfg,records=done,summary=obs,cpu_seconds=process_time()-c,wall_seconds=perf_counter()-t))
    print(json.dumps(obs))


def pairs(shards,arm):
    p=[];differences=Counter();data=[]
    train=cases("train");expected=source_seal(train);code=code_seal();used=set()
    for path in shards:
        s=json.loads(path.read_text());cfg=s["config"]
        if (cfg["width"],cfg["train_seal"],cfg["code"])!=(START_WIDTH,expected,code):
            raise ValueError("incompatible label shard")
        if any(d["id"] in used for d in s["records"]):raise ValueError("intersecting shards")
        used.update(r["id"] for r in s["records"])
        for r in s["records"]:
            for f in r["frontiers"]:
                for l,g in combinations(f["branches"],2):
                    cmp=None;kind=None
                    if l["completed"]!=g["completed"]:
                        cmp=l["completed"]>g["completed"];kind="completion"
                    elif l["completed"] and g["completed"] and arm=="rank_cost":
                        if l["peak_bits"]!=g["peak_bits"]:cmp=l["peak_bits"]<g["peak_bits"];kind="headroom"
                        elif l["calls"]!=g["calls"]:cmp=l["calls"]<g["calls"];kind="dispatches"
                    if cmp is None:continue
                    win,lose=(l,g) if cmp else (g,l)
                    p.append((win["features"],lose["features"]))
                    differences[kind]+=1
                    data.append(r["id"])
    if not p:raise ValueError("no actual pair differences")
    return np.asarray(p,dtype=np.float32),differences,len(set(data))


def fit(a):
    torch.manual_seed(a.seed)
    raw,ds,sources=pairs(a.shards,a.arm)
    if raw.ndim!=3 or raw.shape[-1]!=FEATURE_DIM:raise ValueError("invalid pair dimensions")
    if ds["completion"]==0:raise ValueError("no bounded completion comparisons")
    m=PivotRisk(FEATURE_DIM);op=torch.optim.AdamW(m.parameters(),lr=.006)
    steps=420
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=steps,features=FEATURE_DIM,
             params=sum(q.numel() for q in m.parameters()),data_hashes=[sha(p) for p in a.shards],
             split_seal=source_seal(cases("train")),code=code_seal())
    z=torch.from_numpy(raw)
    a.out.mkdir(parents=True,exist_ok=True);cp=a.out/"resume.pt";history=[];start=0
    if a.resume:
        h=torch.load(cp,weights_only=True,map_location="cpu")
        if h["contract"]!=cfg or not 0<h["step"]<=steps:raise ValueError("resume mismatch")
        start=h["step"];history=h["history"];m.load_state_dict(h["model"]);op.load_state_dict(h["optimizer"])
    elif cp.exists():raise FileExistsError(cp)
    c=process_time();t=perf_counter()
    for i in range(start+1,steps+1):
        scores=m(z);margin=scores[:,0]-scores[:,1];loss=F.softplus(-margin).mean()
        op.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1);op.step()
        if i%105==0:
            history.append(dict(step=i,loss=float(loss.detach()),pair_in_fit=int(margin.gt(0).sum())))
            save(cp,dict(step=i,contract=cfg,model=m.state_dict(),optimizer=op.state_dict(),history=history))
    path=a.out/"weights.npz";tmp=path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),**{k:z.detach().numpy() for k,z in m.state_dict().items()})
    tmp.replace(path)
    atom(a.out/"result.json",dict(config=cfg,history=history,results={"training_pairs":dict(ds),"source_systems":sources},
        weights_sha256=sha(path),wall_seconds=perf_counter()-t,cpu_seconds=process_time()-c))
    print(json.dumps(dict(label_types=ds,source_systems=sources,pairs=len(raw))))


def model_picker(m):
    @torch.inference_mode()
    def pick(e,u,col,s,n,d):
        ids,x=candidate_features(e,u,col,s,n,d)
        if len(ids)<2:return int(ids[0]) if len(ids) else -1
        return select_ranked(ids,m(torch.from_numpy(x)).detach().numpy())
    return pick


def audit(a):
    d=cases("held");seal=source_seal(d)
    if a.n_held:
        # Filter by paired parent i//2 created by data module, retaining the
        # first even number per family rather than cherry-picking outcomes.
        cap=a.n_held
        each=Counter();ordered=[]
        for q in d:
            if each[q[1]]<cap:ordered.append(q);each[q[1]]+=1
        d=ordered
    if not d:raise ValueError("empty held panel")
    m=PivotRisk(FEATURE_DIM).eval();w,cfg=public_model(a.weights)
    if cfg["features"]!=FEATURE_DIM or cfg["code"]!=code_seal():raise ValueError("different model contract")
    m.load_state_dict(w)
    _,b,ar,*_=load_stack(a.stack,a.seed)
    select={"unit_first":None,"height":select_height,"learned":model_picker(m)}
    counts=defaultdict(Counter);details=[]
    c=process_time()
    for cid,f,row in d:
        rr={}
        valid_input=admitted(row,START_WIDTH)
        for name,ss in select.items():
            t=perf_counter()
            if valid_input:
                xx=packed(row,START_WIDTH);z=gauss(*xx,b,ar,unit_first,state_select=ss)
                dur=perf_counter()-t
                k=verify(xx,z)
                success=bool(k["ok"] and z["status"] in VALID)
                z0=dict(status=z["status"],verified=bool(k["ok"]),complete=success,
                    calls=z["calls"],peak_bits=completed_widths(z,xx),seconds=dur,first_failure=z["failure"],
                    pivots=z["pivots"],diagnostic=k.get("diagnostic",""))
                if a.promote and z["status"]=="overflow":
                    t=perf_counter();r=gauss(*xx,b,ar,unit_first,state_select=ss,promote_to=30);spent=perf_counter()-t
                    k=verify(xx,r)
                    z0["promoted"]={"complete":bool(k["ok"] and r["status"] in VALID),
                       "status":r["status"],"calls":r["calls"],"seconds":spent,"promotions":r["promotions"]}
            else:z0=dict(status="input_bound",complete=False,verified=True,calls=0,seconds=perf_counter()-t)
            p=counts[name];p["n"]+=1;p["complete"]+=int(z0["complete"]);p["verified"]+=int(z0["verified"])
            p["uncertified_success"]+=int(z0["status"] in VALID and not z0["verified"])
            p[z0["status"]]+=1;p["total_calls"]+=z0["calls"];p["seconds"]+=z0["seconds"]
            if "promoted" in z0:
                p["retry_attempts"]+=1;p["retry_completed"]+=int(z0["promoted"]["complete"])
            rr[name]=z0
        if all(q["complete"] for q in rr.values()):
            for k,z in rr.items():
                counts[k]["joint_n"]+=1;counts[k]["joint_calls"]+=z["calls"];counts[k]["joint_seconds"]+=z["seconds"]
        details.append(dict(id=cid,family=f,policies=rr))
        print(json.dumps([cid,*[z["status"] for z in rr.values()]]),flush=True)
    atom(a.out,dict(seed=a.seed,training_seed=cfg["seed"],training_arm=cfg["arm"],weights_sha256=sha(a.weights),
        seal=seal,visited_seal=source_seal(d),n=len(d),counts=counts,details=details,cpu_seconds=process_time()-c))
    print(json.dumps(counts))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind",choices=("labels","fit","audit","seal"));p.add_argument("--threads",type=int,default=1)
    p.add_argument("--seed",type=int,choices=(37,83),default=37)
    p.add_argument("--stack",type=Path,default=Path("checkpoints"));p.add_argument("--out",type=Path)
    p.add_argument("--lo",type=int);p.add_argument("--hi",type=int);p.add_argument("--shards",type=Path,nargs="+")
    p.add_argument("--arm",choices=("rank_cost","completion"),default="rank_cost");p.add_argument("--weights",type=Path)
    p.add_argument("--n-held",type=int);p.add_argument("--promote",action="store_true");p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.kind=="seal":
        tr=cases("train");he=cases("held")
        ids=lambda x:{i for i,f,r in x}
        families=lambda x:dict(Counter(f for _,f,_ in x))
        if len(ids(tr))!=len(tr) or len(ids(he))!=len(he) or ids(tr)&ids(he):raise ValueError("cross-split ID duplication")
        print(json.dumps(dict(train=source_seal(tr),held=source_seal(he),n_train=len(tr),n_held=len(he),
             train_families=families(tr),held_families=families(he))))
    elif a.kind=="labels" and a.out and a.lo is not None and a.hi is not None:labels(a)
    elif a.kind=="fit" and a.out and a.shards:fit(a)
    elif a.kind=="audit" and a.out and a.weights:audit(a)
    else:p.error("missing mode-specific args")
