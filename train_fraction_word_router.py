"""Controlled fraction-word routing with numeric magnitudes masked."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save

ADD,SUB,REJECT=range(3)
STEPS=850
ARMS=("global","context")
TOKEN=re.compile(r"<[a-z0-9]+>|[a-z]+(?:'[a-z]+)?|[?.;,]",re.I)
VOC_ROLES=("<a>","<b>","<q0>","<q1>","<q2>","<break>")
UNITS=("cups","miles","inches","grams","yards","liters")
CTX=(
    "<a> picked {u} {unit}. <b> picked {v} {unit}.",
    "<a> has {u} {unit} and <b> has {v} {unit}.",
    "the amount for <a> is {u} {unit}. the amount for <b> is {v} {unit}.",
    "<a> used {u} {unit}. <b> used {v} {unit}.",
    "<a> walked {u} {unit} while <b> walked {v} {unit}.",
    "<a> needs {u} {unit} in total and has used {v} {unit} so far.",
)
QUEST={
    ADD:("how many {unit} did <a> and <b> pick together?",
         "how much do <a> and <b> have in total?",
         "what is the sum of the two amounts?",
         "what are the two amounts combined?"),
    SUB:("how many more {unit} did {who} pick than {alt}?",
         "how much larger is the amount for {who} than the amount for {alt}?",
         "what is the amount for {who} minus the amount for {alt}?",
         "how much does {who} have left to use?"),
    REJECT:("how many times the amount for <a> is the amount for <b>?",
            "how much if you multiply the two amounts?",
            "are the amounts about the same?",
            "what is the largest amount?")
}
HCTX=(
    "before <a> went home, <a> had picked {u} {unit}. as for <b>, the amount was {v} {unit}.",
    "the two amounts were recorded; for <a> it was {u} {unit}, and for <b> it was {v} {unit}.",
    "the target is {u} {unit}. <a> has already used {v} {unit}.",
)
HQUEST={
    ADD:("find the total amount for both <a> and <b>.", "if we put both amounts together, how many {unit} would we have?"),
    SUB:("what is the difference when you subtract {alt}'s amount from {who}'s amount?",
         "compared with {alt}, how much more did {who} pick?",
         "what amount still needs to be used?"),
    REJECT:("how much is each amount if you share it equally?",
            "does the combined amount match an estimate?")
}


def words(s):
    return TOKEN.findall(s.lower().replace("’","'"))


def one(rng,op,held=False,flip=None,context_index=None):
    order=int(rng.integers(2));q0,q1=("<q0>","<q1>") if not order else ("<q1>","<q0>")
    # Quantity IDs always reflect text order, not semantic role.
    who=(int(rng.integers(2)) if flip is None else flip)
    who0,who1=("<a>","<b>") if who==0 else ("<b>","<a>")
    units=UNITS[2:] if held else UNITS[:4]
    unit=units[int(rng.integers(len(units)))]
    choices=HCTX if held else CTX
    domain=len(choices)-1
    idx=int(rng.integers(domain)) if context_index is None else context_index
    if op==SUB and flip is None and (context_index is None) and rng.random()<.19:
        idx=domain
    roles=[0,1] if who==0 else [1,0]
    c=choices[idx].format(u=q0,v=q1,unit=unit)
    # Surface names and order are varied, but slot IDs denote semantic occurrence by preprocessing.
    if order:
        c=c.replace("<a>","<tmp>").replace("<b>","<a>").replace("<tmp>","<b>")
        c=c.replace("<q0>","<tmp>").replace("<q1>","<q0>").replace("<tmp>","<q1>")
        roles=[1-k for k in roles]
    pool=HQUEST if held else QUEST
    if op==SUB:
        if idx==domain:
            query=pool[SUB][-1].format(who="<a>" if not order else "<b>")
            roles=[0,1]  # target amount minus applied/used
        else:
            options=pool[SUB][:-1]
            query=options[int(rng.integers(len(options)))].format(who=who0,alt=who1,unit=unit)
    elif op==ADD:
        query=pool[ADD][int(rng.integers(len(pool[ADD])))].format(unit=unit)
        roles=[0,1]  # for evaluation either order is accepted.
    else:
        mode=int(rng.integers(3))
        if mode==0:
            c+=" <a> also has <q2> "+unit+"."
            query=pool[ADD][int(rng.integers(len(pool[ADD])))].format(unit=unit)
        elif mode==1:
            c=c.replace(" "+unit+"."," "+("meters" if unit!="meters" else "cups")+".",1)
            query=pool[ADD][int(rng.integers(len(pool[ADD])))].format(unit=unit)
        else:
            query=pool[REJECT][int(rng.integers(len(pool[REJECT])))]
        roles=[0,1]
    return c+" <break> "+query,op,roles


def vocabulary():
    # Evaluation-only words deliberately not learned in the fixed training vocabulary.
    train=" ".join((*CTX,*UNITS[:4],"meters",*(q for seq in QUEST.values() for q in seq)))
    return {k:i for i,k in enumerate(("<pad>","<unk>",*sorted(set(words(train))|set(VOC_ROLES))))}


def packed(rows, vocabulary_map=None):
    vocabulary_map=vocabulary() if vocabulary_map is None else vocabulary_map
    line=[];pos=[];length=[];labels=[];loc=[]
    for s,op,ordered in rows:
        ws=words(s)
        if len(ws)>64:raise ValueError("max words exceeded")
        if ws.count("<q0>")!=1 or ws.count("<q1>")!=1:
            raise ValueError("not exactly one reference to each explicit slot")
        line.append([vocabulary_map.get(v,1) for v in ws]+[0]*(64-len(ws)))
        length.append(len(ws))
        pos.append([ws.index("<q0>"),ws.index("<q1>")])
        labels.append(op);loc.append(ordered)
    return [torch.tensor(t) for t in (line,pos,length,labels,loc)]


class Router(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.emb=nn.Embedding(len(vocabulary()),48,padding_idx=0)
        self.gru=nn.GRU(48,48,batch_first=True)
        self.kind=nn.Linear(48,3)
        self.ptr=nn.Sequential(nn.Linear(96,32),nn.GELU(),nn.Linear(32,2))

    def forward(self,x,pos,n):
        e=self.emb(x)
        h,_=self.gru(e)
        i=torch.arange(len(x))
        last=h[i,n-1]
        source=h if self.arm=="context" else e
        z=source[i[:,None],pos]
        p=self.ptr(torch.cat((last[:,None,:].expand(-1,2,-1),z),-1)).transpose(1,2)
        return self.kind(last),p


def seal():
    out={}
    for name,seed,held in (("familiar",18279,False),("new_grammar",18280,True)):
        rng=np.random.default_rng(seed)
        rows=[one(rng,i%3,held=held) for i in range(768)]
        out[name]=rows
    # Exactly same observable story, only directional question is reversed.
    rng=np.random.default_rng(18290)
    c=[]
    for i in range(192):
        seed=int(rng.integers(2**30))
        c += [one(np.random.default_rng(seed),SUB,held=True,flip=k,context_index=i%2) for k in (0,1)]
    out["reversed_twins"]=c
    return out


def hashes(rows):
    h=lambda x:sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(rows),input=h([s for s,_,_ in rows]),labels=h([[o,r] for _,o,r in rows]))


@torch.inference_mode()
def assess(m,d):
    x,p,n,y,r=packed(d)
    z,s=m(x,p,n)
    lab=z.argmax(1);ordered=s.argmax(2)
    same=ordered.eq(r).all(1)
    add_correct=ordered[:,0].ne(ordered[:,1])
    obey=lab.eq(y)&torch.where(y.eq(ADD),add_correct,torch.where(y.eq(SUB),same,True))
    return dict(n=len(y),full=int(obey.sum()),kind=int(lab.eq(y).sum()),
                subtraction_n=int(y.eq(SUB).sum()),subtraction_ordered=int((obey&y.eq(SUB)).sum()),
                reject_n=int(y.eq(REJECT).sum()),reject_correct=int((obey&y.eq(REJECT)).sum()),
                both_twins=int(obey.reshape(-1,2).all(1).sum()) if len(d)==384 else None)


def fit(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=Router(c.arm);opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(z.numel() for z in m.parameters()),
        vocab_sha256=sha256(json.dumps(vocabulary(),sort_keys=True).encode()).hexdigest(),
        init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;history=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("wrong checkpoint")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];history=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,b=perf_counter(),process_time()
    for i in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([174129,c.seed,i]))
        step=[one(rng,k%3) for k in range(48)]
        x,p,n,y,r=packed(step)
        z,s=m(x,p,n)
        mask=y!=REJECT
        a=F.cross_entropy(z,y)
        b_role=F.cross_entropy(s[mask].reshape(-1,2),r[mask].flatten())
        loss=a+.45*b_role
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if i%85==0:
            history.append(dict(step=i,kind=float(a.detach()),roles=float(b_role.detach())))
            save(cp,dict(step=i,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=history))
    h=seal();res={k:assess(m.eval(),s)|{"seal":hashes(s)} for k,s in h.items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w)
    v=dict(config=cfg,results=res,weights_sha256=sha256(w.read_bytes()).hexdigest(),history=history,
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-b)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(v,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=ARMS)
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true")
    p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:hashes(s) for k,s in seal().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("seed, arm and out needed")
    else:fit(a)
