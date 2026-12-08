"""Rank operation/operand programs with one or several offline answer interventions."""
import argparse
from fractions import Fraction
from hashlib import sha256
from itertools import combinations,permutations
import json
from pathlib import Path
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from train_fraction_word_router import words

PROGRAMS=tuple(("ADD",a,b) for a,b in combinations(range(3),2))+tuple(("SUB",a,b) for a,b in permutations(range(3),2))
NO=len(PROGRAMS)
STEPS=750
Q={
    "ADD":("how much did {a} and {b} record together?", "find the total for {a} and {b}.",
           "report the pooled amount contributed by {a} and {b}."),
    "SUB":("how much more did {a} record than {b}?", "subtract the result of {b} from the result of {a}.",
           "give the signed change on moving from {b}'s amount to {a}'s."),
    "REFUSE":("what is the product of the amounts of {a} and {b}?", "how many times is {a}'s amount as large as {b}'s?",
             "express {a}'s amount as a factor of {b}'s.")
}


def lexicon():
    s=" <a> <b> <c> <q0> <q1> <q2> <break> liters miles grams "
    s+=" recorded had the amount for was and the note shows "
    s+=" ".join(q for seq in Q.values() for q in seq[:2])
    return {v:i for i,v in enumerate(("<pad>","<unk>",*sorted(set(words(s)))))}


V=lexicon()


def row(rng,target,style,story):
    people=np.array(["<a>","<b>","<c>"])[rng.permutation(3)].tolist()
    unit=("liters","miles","grams")[int(rng.integers(3))]
    desc=(lambda i:f"{people[i]} recorded <q{i}> {unit}.") if not story else (lambda i:f"the amount for {people[i]} was <q{i}> {unit}.")
    if target==NO:
        kind="REFUSE";l,r=rng.choice(3,2,replace=False).tolist()
    else:kind,l,r=PROGRAMS[target]
    if style==2:
        ctx=" ".join(f"the note shows <q{i}> {unit} for {people[i]}." for i in range(3))
    else:
        ctx=" ".join(desc(i) for i in range(3))
    t=ctx+" <break> "+Q[kind][style].format(a=people[l],b=people[r])
    return t,target


def output(i,vals):
    if i==NO:return None
    kind,a,b=PROGRAMS[i]
    return vals[a]+vals[b] if kind=="ADD" else vals[a]-vals[b]


def supervision(thing,rng,mode):
    # Exact answers are generated outside the neural forward; literals never appear in text.
    small=tuple(Fraction(int(i),3) for i in rng.permutation((2,3,7)))
    more=tuple(Fraction(int(i),5) for i in rng.permutation((2,7,19)))
    probes=[small] if mode=="single" else [small,more]
    return [all(output(i,x)==output(thing,x) for x in probes) for i in range(NO+1)]


def spelling(r):
    t,y=r
    x=words(t)
    ids=[V.get(z,1) for z in x]
    return ids+[0]*(56-len(ids)),[x.index(f"<q{i}>") for i in range(3)],len(x),y


def batch(x):
    return [torch.tensor(z) for z in zip(*(spelling(r) for r in x))]


class Rank(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(len(V),32,padding_idx=0)
        self.reader=nn.GRU(32,40,batch_first=True)
        self.op=nn.Embedding(2,12)
        self.score=nn.Sequential(nn.Linear(132,36),nn.GELU(),nn.Linear(36,1))
        self.refuse=nn.Linear(40,1)
        self.register_buffer("left",torch.tensor([a for _,a,b in PROGRAMS]),persistent=False)
        self.register_buffer("right",torch.tensor([b for _,a,b in PROGRAMS]),persistent=False)
        self.register_buffer("ops",torch.tensor([z=="SUB" for z,_,_ in PROGRAMS],dtype=torch.long),persistent=False)

    def forward(self,x,p,n):
        h,_=self.reader(self.emb(x));i=torch.arange(len(x))
        q=h[i,n-1];slots=h[i[:,None],p]
        l=slots[:,self.left];r=slots[:,self.right]
        z=torch.cat((l,r,q[:,None,:].expand(-1,len(PROGRAMS),-1),
                     self.op(self.ops)[None].expand(len(x),-1,-1)),-1)
        return torch.cat((self.score(z).squeeze(-1),self.refuse(q)),-1)


def train_ids():
    return [i for i,k in enumerate(PROGRAMS) if k not in (("ADD",0,2),("SUB",2,0))]+[NO]


def hold():
    rng=np.random.default_rng(810220);old=[];new=[];novel=[];pair=[]
    for i in range(512):
        item=train_ids()[i%len(train_ids())]
        old.append(row(rng,item,i%2,(i//2)%2))
        j=[PROGRAMS.index(("ADD",0,2)),PROGRAMS.index(("SUB",2,0)),NO][i%3]
        new.append(row(rng,j,i%2,(i//2)%2))
        novel.append(row(rng,j,2,(i//2)%2))
    a,b=PROGRAMS.index(("SUB",2,0)),PROGRAMS.index(("SUB",0,2))
    for i in range(192):
        seed=int(rng.integers(1<<30))
        pair.extend(row(np.random.default_rng(seed),t,i%2,(i//2)%2) for t in (a,b))
    return dict(new_instances=old,untrained_slot_pairs=new,unfamiliar_questions=novel,reversed_slot_twins=pair)


def seal(d):
    h=lambda x:sha256(json.dumps(x,separators=(",",":")).encode()).hexdigest()
    return dict(n=len(d),inputs=h([x[0] for x in d]),programs=h([x[1] for x in d]))


@torch.inference_mode()
def measure(model,rows,twin=False):
    x,p,n,y=batch(rows);out=model(x,p,n).argmax(1);ok=out.eq(y)
    op=torch.tensor([0 if q=="ADD" else 1 for q,*_ in PROGRAMS]+[2])
    return dict(n=len(y),joint=int(ok.sum()),operator=int(op[y].eq(op[out]).sum()),
                false_accepts=int((y.eq(NO)&out.ne(NO)).sum()),
                paired=int(ok.reshape(-1,2).all(1).sum()) if twin else None,seal=seal(rows))


def run(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=Rank();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(a.numel() for a in m.parameters()),
             vocab_sha256=sha256(json.dumps(V,sort_keys=True).encode()).hexdigest(),
             init_sha256=sha256(b"".join(a.detach().numpy().tobytes() for a in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;history=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("resume must match")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];history=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,b=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([810250,c.seed,step]))
        ids=train_ids();raw=[];masks=[]
        for j in range(48):
            target=ids[(j+step)%len(ids)]
            raw.append(row(rng,target,int(rng.integers(2)),int(rng.integers(2))))
            masks.append(supervision(target,rng,c.arm))
        x,p,n,y=batch(raw);allowed=torch.tensor(masks)
        if not allowed[torch.arange(len(y)),y].all():raise ValueError("lost reference candidate")
        z=m(x,p,n)
        loss=(torch.logsumexp(z,dim=1)-torch.logsumexp(z.masked_fill(~allowed,-1e5),dim=1)).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%75==0:
            history.append(dict(step=step,loss=float(loss.detach()),allowed_per_example=float(allowed.sum(1).float().mean()),
                                ambiguous_examples=int(allowed.sum(1).gt(1).sum())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=history))
    results={k:measure(m.eval(),d,k.endswith("twins")) for k,d in hold().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w)
    v=dict(config=cfg,results=results,history=history,weights_sha256=sha256(w.read_bytes()).hexdigest(),
           wall_seconds=perf_counter()-t,cpu_seconds=process_time()-b)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(v,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("single","intersection"));p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    a=p.parse_args()
    if a.print_seals:print(json.dumps({k:seal(v) for k,v in hold().items()},indent=2))
    elif None in (a.seed,a.arm,a.out):p.error("seed, arm and out are required")
    else:run(a)
