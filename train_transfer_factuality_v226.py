"""Controlled epistemic scope: match facts and compose participant role with event status."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import random,re
from pathlib import Path
from experiment_queue import atomic,read

NAMES=("mira","tari","oskar","niko","rowan","iris","lina","noel","ren","vera","sami","tesa")
FORMS={
 "fit":(
    ("the clerk did confirm that {d} did pass {n} {u} to {r}",
     "the clerk did confirm that {d} did not pass {n} {u} to {r}",
     "the clerk did not confirm that {d} did pass {n} {u} to {r}"),
    ("the record did show that {r} did receive {n} {u} from {d}",
     "the record did show that {r} did not receive {n} {u} from {d}",
     "the record did not show that {r} did receive {n} {u} from {d}"),
    ("the witness established that {d} handed {n} {u} to {r}",
     "the witness established that {d} never handed {n} {u} to {r}",
     "the witness could not say whether {d} handed {n} {u} to {r}"),
    ("it was settled that {r} actually got {n} {u} from {d}",
     "it was settled that {r} did not get {n} {u} from {d}",
     "it was unsettled whether {r} got {n} {u} from {d}"),
 ),
 "shifted":(
    ("the ledger did certify that {d} did send {n} {u} to {r}",
     "the ledger did certify that {d} did not send {n} {u} to {r}",
     "the ledger did not certify that {d} did send {n} {u} to {r}"),
    ("that {r} collected {n} {u} from {d} was verified",
     "that {r} collected {n} {u} from {d} was ruled out",
     "whether {r} collected {n} {u} from {d} was left open"),
    ("the review found a transfer of {n} {u} from {d} to {r} took place",
     "the review found a transfer of {n} {u} from {d} to {r} had not taken place",
     "a transfer of {n} {u} from {d} to {r} could neither be confirmed nor ruled out"),
 ),
}
QUERY=("what do we know about the change for {e} caused by this one transfer",
       "using only the statement what is the net change for {e} from the transfer",
       "give the stock change attributable to this event for {e}")
def t(s):return tuple(re.findall(r"[a-z]+|#",re.sub(r"\d+","#",s.lower())))
def make(kind,n,seed,sealed=None):
    rng=random.Random(seed);seen=set(sealed or ());data=[]
    while len(data)<n:
        d,r=rng.sample(NAMES,2);v=rng.randint(2,99)
        family=rng.randrange(len(FORMS[kind]))
        texts=[t(x.format(n=v,d=d,r=r,u=rng.choice(("beads",)))) for x in FORMS[kind][family]]
        # Vary an irrelevant clause while preserving the same clue count and body within all three states.
        context=t(rng.choice(("this statement is the only available evidence",
                              "no other information is given in the report",
                              "this excerpt contains what is known so far")))
        p=rng.randrange(2);texts=tuple(c+context if p else context+c for c in texts)
        if texts in seen:continue
        seen.add(texts)
        queries=tuple(t(rng.choice(QUERY).format(e=z)) for z in (d,r))
        data.append((texts,queries,family,Counter(texts[1])==Counter(texts[2])))
    return data
def cohort():
    f=make("fit",480,22601)
    other=make("fit",100,22603,{x[0] for x in f});h=make("shifted",120,22609)
    assert all(x[3] for x in h if x[2]==0)
    return {"fit":f,"known":other,"shifted":h}
def train(args,ds):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.manual_seed(args.seed);rng=random.Random(args.seed)
    vocab={w:i+2 for i,w in enumerate(sorted({w for e,q,_,__ in ds["fit"] for seq in e+q for w in seq}))}
    def packed(rows):
        lens=torch.tensor(list(map(len,rows)));n=max(map(len,rows))
        tokens=torch.tensor([[vocab.get(w,1) for w in r]+[0]*(n-len(r)) for r in rows])
        return tokens,lens
    def batch(rows):
        body=[];q=[];s=[];r=[];y=[]
        for stories,queries,_,__ in rows:
            for st,text in enumerate(stories):
                for side,qtext in enumerate(queries):
                    body.append(text);q.append(qtext);s.append(st);r.append(side)
                    y.append(side if st==0 else st+1)
        return (*packed(body),*packed(q),torch.tensor(s),torch.tensor(r),torch.tensor(y))
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.enc=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.src=nn.Linear(48,3);self.role=nn.Linear(96,2)
            self.joint=nn.Sequential(nn.Linear(101,56),nn.Tanh(),nn.Linear(56,4))
        def forward(self,b,n,q,m):
            def core(t,l):
                p=nn.utils.rnn.pack_padded_sequence(self.emb(t),l,batch_first=True,enforce_sorted=False)
                h=self.enc(p)[1];return torch.cat((h[0],h[1]),-1)
            h=core(b,n);z=torch.cat((h,core(q,m)),-1)
            sl=self.src(h);rl=self.role(z)
            aux=self.joint(torch.cat((z,sl,rl),-1))
            if args.arm=="factor":
                s=(sl+aux[:,:3]).log_softmax(-1)
                r=(rl+torch.stack((-aux[:,3],aux[:,3]),-1)).log_softmax(-1)
                return torch.cat((s[:,0:1]+r,s[:,1:]),-1),sl,rl
            return aux,sl,rl
    model=Net();init=sha256(b"".join(x.detach().numpy().tobytes() for x in model.parameters())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(260):
        body,n,q,m,g,h,y=batch(rng.sample(ds["fit"],10))
        logits,s,r=model(body,n,q,m)
        opt.zero_grad()
        (F.cross_entropy(logits,y)+.35*F.cross_entropy(s,g)+.35*F.cross_entropy(r,h)).backward()
        opt.step()
    model.eval();out={}
    with torch.inference_mode():
        for k,rows in ds.items():
            c=Counter()
            for i in range(0,len(rows),16):
                block=rows[i:i+16];body,n,q,m,g,h,y=batch(block);logits,s,r=model(body,n,q,m)
                pred=logits.argmax(-1);good=(pred==y).reshape(-1,6)
                c["groups"]+=len(block);c["full_groups"]+=int(good.all(-1).sum())
                c["output_correct"]+=int(good.sum());c["total_outputs"]+=len(y)
                c["status_aux_correct"]+=int((s.argmax(-1)==g).sum());c["role_aux_correct"]+=int((r.argmax(-1)==h).sum())
                c["false_zero_when_unknown"]+=int(((pred==2)&(y==3)).sum())
                c["false_known_when_unknown"]+=int(((pred!=3)&(y==3)).sum())
                for j,(_,__,fam,bag) in enumerate(block):
                    c[f"family_{fam}_groups"]+=1;c[f"family_{fam}_full"]+=int(good[j].all())
                    if bag:c["same_bag_groups"]+=1;c["same_bag_all_denied_and_unresolved"]+=int(good[j,2:].all())
            out[k]=c
    ckpt=args.out.with_suffix(".pt");tmp=ckpt.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),vocabulary=vocab,seed=args.seed,arm=args.arm),tmp);tmp.replace(ckpt)
    return dict(seed=args.seed,arm=args.arm,results=out,parameters=sum(x.numel() for x in model.parameters()),initialization_sha256=init,
                weight_sha256=sha256(ckpt.read_bytes()).hexdigest(),updates=260)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,choices=(1,),required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("joint","factor"));a=p.parse_args()
    ds=cohort();seals={k:sha256(json.dumps(v).encode()).hexdigest() for k,v in ds.items()}
    if not a.arm:atomic(a.out,dict(admitted=True,seals=seals,groups={k:len(v) for k,v in ds.items()}));raise SystemExit
    assert read(a.out.with_name("v226-factuality-seal.json"))["seals"]==seals
    atomic(a.out,dict(seals=seals,**train(a,ds)))
