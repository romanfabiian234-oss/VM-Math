"""V416: matched scratch plan optimization on exact, grounded GSM8K traces."""
import argparse, collections, datetime, hashlib, json, math, os, random, re, resource, time
from pathlib import Path
from fractions import Fraction
import torch
from torch import nn
from torch.nn import functional as F

SHA={"train":"17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
     "test":"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"}
CALC=re.compile(r"\s*(\d+)\s*([+\-*/])\s*(\d+)\s*=\s*(\d+)\s*")
TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]",re.I)
OPS="+-*/"
def calc(a,o,b):
    if o==0:return a+b
    if o==1:return a-b
    if o==2:return a*b
    return a//b if b and a%b==0 else None
def screen(raw):
    q=raw["question"]; trace=raw["answer"]
    if re.search(r"\d[.,:/-]\d|(?<!\d)-\d",q):return None
    m=[CALC.fullmatch(t) for t in re.findall(r"<<([^<>]+)>>",trace)]
    if len(m)!=2 or not all(m):return None
    a,o,b,c=m[0].groups(); d,p,e,f=m[1].groups()
    a,b,c,d,e,f=map(int,(a,b,c,d,e,f));o,p=OPS.index(o),OPS.index(p)
    if calc(a,o,b)!=c or calc(d,p,e)!=f:return None
    if d==c and e!=c:z=e
    elif e==c and d!=c and p in (0,2):z=d
    else:return None
    end=re.search(r"####\s*(\d+)\s*$",trace)
    if not end or int(end[1])!=f:return None
    tx=TOKEN.findall(q.lower().replace("’","'"))
    ns=[int(t) for t in tx if t.isascii() and t.isdigit()]
    if not 3<=len(ns)<=6 or len(set(ns))!=len(ns) or len({a,b,z})!=3 or not {a,b,z}<=set(ns) or len(tx)>150:return None
    i,j,k=map(ns.index,(a,b,z))
    if o in (0,2):i,j=sorted((i,j))
    mask=tuple("<n>" if t.isascii() and t.isdigit() else t for t in tx)
    return mask,(i,j,k,o,p),tuple(ns),f
def load(split,path):
    b=Path(path).read_bytes()
    if hashlib.sha256(b).hexdigest()!=SHA[split]:raise ValueError("untrusted source revision")
    return [s for l in b.splitlines() if (s:=screen(json.loads(l))) is not None]
def panels(train_path,test_path,read_held=True):
    seen=set(); train=[]; dev=[]
    for item in load("train",train_path):
        stem,*_=item
        if stem in seen:continue
        seen.add(stem)
        h=int(hashlib.sha256(" ".join(stem).encode()).hexdigest(),16)
        (dev if h%7==0 else train).append(item)
    if len(train)<160 or len(dev)<20:raise ValueError("ineligible stage")
    test=[]
    if read_held:
        for item in load("test",test_path):
            if item[0] not in seen:test.append(item);seen.add(item[0])
        if len(test)<20:raise ValueError("official test cohort underpowered")
    v={s:i+2 for i,s in enumerate(sorted({v for r in train for v in r[0]}))}
    if "<n>" not in v:raise ValueError("no physical anchors")
    return (train,dev,test),v
def batch(rows,v,ix,perturb=False):
    seq=[];pos=[]; gold=[]; vals=[]; ans=[]
    for i in ix:
        t,y,n,a=rows[i]
        if perturb:
            # Remove harmless terminal punctuation and normalize quote punctuation.
            t=tuple(w for w in t if w not in {"?",".",",",";",'"'})
        z=[v.get(w,1) for w in t]
        u=[i for i,w in enumerate(t) if w=="<n>"]
        seq.append(z);pos.append(u+[0]*(6-len(u))); gold.append(y);vals.append(n);ans.append(a)
    length=max(map(len,seq))
    tokens=torch.tensor([z+[0]*(length-len(z)) for z in seq])
    positions=torch.tensor(pos)
    valid=torch.arange(6)[None,:]<torch.tensor([len(n) for n in vals])[:,None]
    return tokens,positions,valid,torch.tensor(gold),vals,ans
class Net(nn.Module):
    def __init__(self,v):
        super().__init__()
        self.emb=nn.Embedding(v,80,padding_idx=0)
        self.rnn=nn.GRU(80,96,batch_first=True,bidirectional=True,num_layers=2,dropout=.1)
        self.ptr=nn.Sequential(nn.Linear(384,96),nn.GELU(),nn.Linear(96,3))
        self.op=nn.Sequential(nn.Linear(192,96),nn.GELU(),nn.Linear(96,8))
    def forward(self,x,p,valid):
        v,l=x.ne(0),x.ne(0).sum(1)
        z=nn.utils.rnn.pack_padded_sequence(self.emb(x),l.cpu(),batch_first=True,enforce_sorted=False)
        y,_=self.rnn(z); y,_=nn.utils.rnn.pad_packed_sequence(y,batch_first=True,total_length=x.size(1))
        q=(y*v[:,:,None]).sum(1)/l[:,None]
        h=y[torch.arange(len(x))[:,None],p]
        ptr=self.ptr(torch.cat((h,q[:,None,:].expand(-1,6,-1)),dim=2)).transpose(1,2)
        return ptr.masked_fill(~valid[:,None,:],-1e4),self.op(q).view(len(x),2,4)
def loss_of(arm,ptr,op,g,valid):
    a=F.cross_entropy(ptr.flatten(0,1),g[:,:3].reshape(-1))
    b=F.cross_entropy(op.flatten(0,1),g[:,3:].reshape(-1))
    if arm==0:return a+b
    # Penalize confusion between operand directions for noncommutative operations
    # and between the three marked slots and genuine out-of-plan numeric distractors.
    z=ptr.gather(2,g[:,:3,None]).squeeze(2)
    rev=ptr[:,0].gather(1,g[:,1,None]).squeeze()+ptr[:,1].gather(1,g[:,0,None]).squeeze()
    noncomm=(g[:,3]==1)|(g[:,3]==3)
    contrast_dir=(F.softplus(1+rev-z[:,0]-z[:,1])*noncomm).sum()/max(1,int(noncomm.sum()))
    distract=valid.clone();distract.scatter_(1,g[:,:3],False)
    mx=ptr.masked_fill(~distract[:,None,:],-1e4).amax(2)
    contrast_dist=(F.softplus(1+mx-z)*distract.any(1)[:,None]).mean()
    return a+b+.2*contrast_dir+.3*contrast_dist
def score(model,rows,v,*,constrained=False,perturb=False):
    c=collections.Counter()
    model.eval()
    with torch.no_grad():
        for k in range(0,len(rows),32):
            x,p,ok,truth,nums,answers=batch(rows,v,range(k,min(k+32,len(rows))),perturb)
            p,o=model(x,p,ok); o=o.argmax(2).tolist()
            for j,ns in enumerate(nums):
                if constrained:
                    from itertools import permutations
                    i1,i2,i3=max(permutations(range(len(ns)),3),key=lambda u:sum(float(p[j,k,i]) for k,i in enumerate(u)))
                else:i1,i2,i3=p[j].argmax(1).tolist()
                o1,o2=o[j]
                if o1 in (0,2):i1,i2=sorted((i1,i2))
                pred=[i1,i2,i3,o1,o2]
                gold=truth[j].tolist()
                c["n"]+=1;c["exact_plan"]+=pred==gold
                i=calc(ns[i1],o1,ns[i2])
                c["exact_answer"]+=i is not None and calc(i,o2,ns[i3])==answers[j]
                c["with_unused_quantities"]+=len(ns)>3
                c["unused_exact_plan"]+=len(ns)>3 and pred==gold
    model.train()
    return dict(c)
def atomic_json(p,x):
    p=Path(p);t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(x,indent=2,sort_keys=True));os.replace(t,p)
def journal(p,event,**extra):
    row=dict(event=event,t=time.time(),mono=time.monotonic(),cpu_s=time.process_time(),pid=os.getpid(),**extra)
    with open(p,"a",encoding="utf-8") as f:
        f.write(json.dumps(row,sort_keys=True)+"\n");f.flush();os.fsync(f.fileno())
def checkpoint(p,models,opts,seeds_done,seed,step,best=False):
    p=Path(p);t=p.with_suffix(".tmp")
    torch.save({"models":[m.state_dict() for m in models],"opt":[o.state_dict() for o in opts],
      "seed":seed,"completed_seeds":seeds_done,"steps":step,"best":best},t)
    os.replace(t,p)
def fit(a):
    run_start=time.monotonic();cpu0=time.process_time()
    (train,dev,held),v=panels(a.train,a.test,read_held=False)
    if a.calibrate:
        seeds=(37,); steps=a.steps
    else:
        seeds=(37,83);steps=a.steps
        if not 500<=steps<=35000:raise ValueError("unreasonable calibrated workload")
        if Path(a.progress).exists():raise ValueError("do not overwrite launch evidence")
        journal(a.progress,"training_started",fit=len(train),development=len(dev),planned_steps_per_seed=steps)
    summaries=[]; time_cap_hit=False
    for seed in seeds:
        torch.manual_seed(seed); nets=[Net(len(v)+2)]
        nets.append(Net(len(v)+2));nets[1].load_state_dict(nets[0].state_dict())
        opts=[torch.optim.AdamW(x.parameters(),lr=.002) for x in nets]
        sch=[torch.optim.lr_scheduler.OneCycleLR(o,.002,total_steps=steps,pct_start=.1) for o in opts]
        rng=random.Random(seed+7355);span_start=time.monotonic();sample=[];best=[(-1,None),(-1,None)]
        for step in range(1,steps+1):
            ix=rng.choices(range(len(train)),k=24);x,p,ok,g,*_=batch(train,v,ix)
            one=time.monotonic()
            for arm,(model,opt,s) in enumerate(zip(nets,opts,sch)):
                torch.manual_seed(seed*100003+step)
                opt.zero_grad(set_to_none=True)
                ptr,op=model(x,p,ok);loss=loss_of(arm,ptr,op,g,ok)
                loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();s.step()
            sample.append(time.monotonic()-one)
            if not a.calibrate and (step%100==0 or step==steps):
                journal(a.progress,"optimizer_progress",seed=seed,step=step,budget=steps,
                        last_losses=[float(loss.detach())])
                checkpoint(Path(a.bundle)/f"seed-{seed}-active.pt",nets,opts,len(summaries),seed,step)
            if not a.calibrate and (step%300==0 or step==steps):
                for i,n in enumerate(nets):
                    metric=score(n,dev,v,constrained=True)
                    val=(metric["exact_plan"],metric["exact_answer"])
                    if best[i][1] is None or val>best[i][0]:
                        z=Path(a.bundle)/f"seed-{seed}-arm-{i}-best.pt";tmp=z.with_suffix(".tmp")
                        torch.save(n.state_dict(),tmp);os.replace(tmp,z);best[i]=(val,step)
                    journal(a.progress,"development_checkpoint",seed=seed,arm=i,step=step,metrics=metric)
            if not a.calibrate and time.monotonic()-run_start>1740:
                time_cap_hit=True;break
        if a.calibrate:
            stats={"p50_pair_step_s":sorted(sample[8:])[len(sample[8:])//2],"wall_s":time.monotonic()-span_start,
                   "fit":len(train),"dev":len(dev),"params":sum(x.numel() for x in nets[0].parameters())}
            print(json.dumps(stats));return
        # Always preserve final state for a recovered read-only evaluation.
        if not all(t[1] is not None for t in best):
            for i,n in enumerate(nets):
                z=Path(a.bundle)/f"seed-{seed}-arm-{i}-best.pt";tmp=z.with_suffix(".tmp")
                torch.save(n.state_dict(),tmp);os.replace(tmp,z)
        checkpoint(Path(a.bundle)/f"seed-{seed}-active.pt",nets,opts,len(summaries),seed,step)
        summaries.append({"seed":seed,"steps":step,"planned":steps,"best_development":best,
                          "wall_s":time.monotonic()-span_start})
        if time_cap_hit:break
    journal(a.progress,"training_finished",wall_s=time.monotonic()-run_start,cpu_s_total=time.process_time()-cpu0,
            reason="wall_budget_guard" if time_cap_hit else "fixed_update_budget_complete")
    atomic_json(a.out,{"route":"evaluate_frozen","seeds":summaries,"vocab":v,"fit":len(train),
                       "development":len(dev),"time_cap_hit":time_cap_hit,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024})
def evaluate(a):
    run=time.time()
    journal(a.progress,"next_experiment_started",kind="frozen_checkpoint_decoding")
    r=json.loads(Path(a.receipt).read_text())
    (_,_,test),v=panels(a.train,a.test)
    if v!=r["vocab"]:raise ValueError("checkpoint vocabulary mismatch")
    scores=[];common=collections.Counter(t[1] for t in panels(a.train,a.test,read_held=False)[0][0]).most_common(1)[0][0]
    exact=sum(tuple(common)==x[1] for x in test)
    for rec in r["seeds"]:
        for arm in (0,1):
            m=Net(len(v)+2)
            m.load_state_dict(torch.load(Path(a.bundle)/f"seed-{rec['seed']}-arm-{arm}-best.pt",weights_only=True,map_location="cpu"))
            scores.append({"seed":rec["seed"],"arm":"supervised" if arm==0 else "role_margin",
               "greedy_exact":score(m,test,v), "unique_constrained":score(m,test,v,constrained=True),
               "punctuation_invariance_probe":score(m,test,v,constrained=True,perturb=True)})
    journal(a.progress,"next_experiment_finished",wall_s=time.time()-run)
    atomic_json(a.out,{"route":"completed","scores":scores,"test":len(test),"fixed_plan_exact":exact,
                       "trained_seeds":len(r["seeds"]),"training_hit_wall_guard":r["time_cap_hit"]})
def main():
    p=argparse.ArgumentParser()
    for k in ("train","test","bundle","progress","out"):p.add_argument("--"+k,required=True)
    p.add_argument("--stage",choices=["fit","evaluate"],default="fit")
    p.add_argument("--threads",type=int,choices=[1,2],default=1);p.add_argument("--steps",type=int,default=42)
    p.add_argument("--receipt");p.add_argument("--calibrate",action="store_true");a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    if a.stage=="fit":fit(a)
    else:evaluate(a)
if __name__=="__main__":main()
