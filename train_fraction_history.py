"""Test matched temporal curricula without training on original author examples."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_fraction_focus import FocusRouter,extend
from train_fraction_word_router import ADD,SUB,REJECT,one,packed,vocabulary,words

STEPS=900
AFTERS=("","Show your reasoning.","Explain how you know.")
TRAIN_PERIODS=(("in the morning","after a break"),("during the first round","in the next round"),
               ("on monday","on tuesday"),("at the first station","at the second station"))
HELD_PERIODS=(("shortly before lunch","later that afternoon"),("in the opening session","when work resumed"),
              ("before sunset","when the next shift began"))
UNIT=("feet","meters","cups","liters","pounds","gallons")


def temporal(rng,kind,repeated,held=False):
    periods=HELD_PERIODS if held else TRAIN_PERIODS
    a,b=periods[int(rng.integers(len(periods)))]
    u=UNIT[int(rng.integers(len(UNIT)))]
    vt=("<a>","<a>" if repeated else "<b>")
    if kind==ADD:
        if held:
            c=f"{a}, {vt[0]} recorded <q0> {u}. {b}, {vt[1]} put another <q1> {u} with what was already there."
            q=f"how much {u} is accounted for across the two times?"
        else:
            c=f"{a}, {vt[0]} placed <q0> {u} into the supply. {b}, {vt[1]} placed <q1> more {u} into the same supply."
            q=f"how much {u} was put in across the two rounds?"
    elif kind==SUB:
        if held:
            c=f"{a}, {vt[0]} recorded <q0> {u}. {b}, {vt[1]} took away <q1> {u} from what was there."
            q=f"what amount of {u} remained at the end?"
        else:
            c=f"{a}, {vt[0]} had <q0> {u} in the supply. {b}, {vt[1]} removed <q1> {u} from the same supply."
            q=f"how much {u} remained after the two rounds?"
    else:
        reject_case=int(rng.integers(3))
        if reject_case==0:
            c=f"{a}, {vt[0]} placed <q0> {u} into the supply. {b}, {vt[1]} placed <q1> {u} in each container."
            q="how many times larger is the amount put in the supply?"
        elif reject_case==1:
            c=f"{a}, {vt[0]} placed <q0> {u} into the supply. {b}, {vt[1]} recorded <q1> days for the work."
            q="what is the amount put in across the two rounds?"
        else:
            c=f"{a}, {vt[0]} placed <q0> {u}. {b}, {vt[1]} placed <q1> {u} and found <q2> {u}."
            q="how much was there altogether?"
    return f"{c} <break> {q}",kind,[0,1]


def cvocab():
    names=set(vocabulary())-{"<pad>","<unk>"}
    rng=np.random.default_rng(432901)
    req=[temporal(rng,i%3,True) for i in range(500)]
    text=" ".join([s for s,_,_ in req]+list(AFTERS))
    names.update(words(text))
    return {v:i for i,v in enumerate(("<pad>","<unk>",*sorted(names)))}


VC=cvocab()


def pack(rows):
    return packed(rows,VC)


class History(FocusRouter):
    def __init__(self):
        super().__init__("focus")
        self.emb=nn.Embedding(len(VC),48,padding_idx=0)


def panels():
    result={}
    for group,seed in (("phase_a",432913),("phase_b",432914)):
        rng=np.random.default_rng(seed)
        raw=[]
        for j in range(768):
            sign=j%3
            raw.append(extend(temporal(rng,sign,True,held=True),AFTERS[j%3]))
        result[group]=raw
    rng=np.random.default_rng(432991)
    independent=[extend(one(rng,j%3),AFTERS[j%3]) for j in range(768)]
    result["old_family"]=independent
    return result


def hash_packet(rows):
    h=lambda vals:sha256(json.dumps(vals,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(rows),inputs=h([x[0] for x in rows]),labels=h([x[1:] for x in rows]))


def batch(rows):
    return *pack([r[:3] for r in rows]),torch.tensor([r[3] for r in rows])


@torch.inference_mode()
def evaluate(m,source):
    x,p,n,y,r,f=batch(source)
    q,s,z=m.details(x,p,n)
    k=q.argmax(1);o=s.argmax(2)
    roles=torch.where(y==SUB,o.eq(r).all(1),torch.where(y==ADD,o[:,0].ne(o[:,1]),True))
    solved=k.eq(y)&roles
    return dict(n=len(y),full=int(solved.sum()),addition=int((solved&y.eq(ADD)).sum()),
                subtraction=int((solved&y.eq(SUB)).sum()),refusal=int((solved&y.eq(REJECT)).sum()),
                focus=int(z.argmax(1).eq(f).sum()),predicted=k.bincount(minlength=3).tolist(),
                source=hash_packet(source))


def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=History();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(x.numel() for x in m.parameters()),
        vocab_sha256=sha256(json.dumps(VC,sort_keys=True).encode()).hexdigest(),
        init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;hist=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("wrong resume state")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,tc=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([432931,c.seed,step]))
        rows=[]
        for j in range(48):
            if (j//3)%2==0:
                row=temporal(rng,j%3,c.arm=="repeated")
            else:
                row=one(rng,j%3)
            rows.append(extend(row,AFTERS[int(rng.integers(3))]))
        x,p,n,y,ij,k=batch(rows);q,s,z=m.details(x,p,n);use=y!=REJECT
        loss=F.cross_entropy(q,y)+.45*F.cross_entropy(s[use].reshape(-1,2),ij[use].flatten())+.35*F.cross_entropy(z,k)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%90==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,history=hist,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg))
    rs={k:evaluate(m.eval(),x) for k,x in panels().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in m.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,results=rs,weights_sha256=sha256(w.read_bytes()).hexdigest(),history=hist,
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-tc)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("repeated","distinct"));p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:hash_packet(v) for k,v in panels().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("seed, arm and out required")
    else:run(a)
