"""Direction/none from one completed transfer, with auxiliary participant-role grounding."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random,re
from experiment_queue import atomic,read

NAMES=("mira","rowan","tesa","niko","vera","iris","oskar","lina","rene","noel","paz","tari")
VERBS={
 "fit":(
  ("{d} gave {n} {u} to {r}","{r} received {n} {u} from {d}"),
  ("{d} delivered {n} {u} to {r}","{r} was given {n} {u} by {d}"),
  ("{d} passed {n} {u} to {r}","{r} accepted {n} {u} from {d}"),
  ("{d} handed over {n} {u} to {r}","{r} was handed {n} {u} by {d}"),
 ),
 "anchor":(
  ("{d} donated {n} {u} to {r}","{r} collected {n} {u} from {d}"),
  ("{d} conveyed {n} {u} to {r}","{r} got {n} {u} from {d}"),
  ("{d} turned over {n} {u} to {r}","{r} acquired {n} {u} from {d}"),
 ),
 "syntax":(
  ("the {n} {u} that belonged to {d} became the property of {r}","the new holder of the {n} {u} was {r} the former holder was {d}"),
  ("from {d} came the {n} {u} that went into the stock of {r}","to {r} went the {n} {u} previously held by {d}"),
  ("the move of {n} {u} was from the collection of {d} into the collection of {r}","the {n} {u} ended in the stock of {r} after leaving the stock of {d}"),
 ),
}
QS={"fit":("how did the holdings of {e} change","what was the inventory change for {e}","give the change in stock for {e}"),
    "new":("what net inventory movement did {e} experience","state the difference in {e} inventory caused by this event")}
def toks(s):return tuple(re.findall(r"[a-z]+|#",re.sub(r"\d+","#",s.lower())))
def build(k,n,seed,*,forms=None,query_forms=None):
    rng=random.Random(seed);seen=set();out=[]
    while len(out)<n:
        d,r,b=rng.sample(NAMES,3)
        t=rng.choice(VERBS[k] if forms is None else forms)[rng.randrange(2)]
        e=t.format(d=d,r=r,n=rng.randint(1,40),u=rng.choice(("cards","beads","shells","tokens")))
        context=rng.choice((f"{b} observed the exchange",f"{b} watched without participating",f"{b} was nearby"))
        e=rng.choice((e+" . "+context,context+" . "+e))
        q=toks(e)
        if q in seen:continue
        seen.add(q)
        gold=tuple(0 if z==d else 1 if z==r else 2 if z==b else -100 for z in q)
        goals=[]
        targets=[(d,0),(r,1),(b,2)];rng.shuffle(targets)
        query_pool=query_forms or (QS["fit"] if k=="fit" else QS["fit"]+QS["new"])
        for who,y in targets:
            qtext=toks(rng.choice(query_pool).format(e=who))
            goals.append((qtext,y))
        assert sorted(x for x in gold if x>=0)==[0,1,2]
        out.append((q,gold,tuple(goals)))
    return out
def score(a,sets,*,bottleneck=False):
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1);torch.manual_seed(a.seed);rng=random.Random(a.seed)
    vocab={w:i+2 for i,w in enumerate(sorted({w for e,_,gs in sets["fit"] for q,_ in gs for w in e+q}))}
    def pack(xs):
        lens=torch.tensor(list(map(len,xs)));n=max(map(len,xs))
        ids=torch.tensor([[vocab.get(x,1) for x in r]+[0]*(n-len(r)) for r in xs])
        return ids,lens
    def batch(groups):
        ev=[];questions=[];ys=[];ts=[]
        for e,t,g in groups:
            for q,y in g:
                ev.append(e);questions.append(q);ys.append(y);ts.append(t)
        bi,bl=pack(ev);qi,ql=pack(questions);n=bi.shape[1]
        return bi,bl,qi,ql,torch.tensor(ys),torch.tensor([list(t)+[-100]*(n-len(t)) for t in ts])
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.enc=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.align=nn.Linear(48,48)
            self.role=nn.Linear(48,3)
            self.classifier=nn.Sequential(nn.Linear(99,48),nn.Tanh(),nn.Linear(48,3))
        def forward(self,b,n,q,m):
            def encode(z,l):
                packed=nn.utils.rnn.pack_padded_sequence(self.emb(z),l,batch_first=True,enforce_sorted=False)
                return self.enc(packed)
            u,st=encode(b,n);h=nn.utils.rnn.pad_packed_sequence(u,batch_first=True)[0]
            _,qt=encode(q,m);qt=torch.cat((qt[0],qt[1]),-1)
            logits=(self.align(h)*qt[:,None,:]).sum(-1)*48**-.5
            logits=logits.masked_fill((b==0),-1e4)
            rr=self.role(h)
            if bottleneck:
                side=self.classifier(torch.cat((h,qt[:,None,:].expand_as(h),rr),-1)).mean(-1)
                align=(logits+side).log_softmax(-1)
                typed=(align[:,:,None]+rr.log_softmax(-1)).logsumexp(1)
                return typed,rr
            t=logits.softmax(-1)
            v=(t[:,:,None]*h).sum(1)
            features=torch.cat((v,qt,(t[:,:,None]*rr).sum(1)),-1)
            return self.classifier(features),rr
    net=Net()
    check=sha256(b"".join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    for _ in range(280):
        bi,bl,qi,ql,y,t=batch(rng.sample(sets["fit"],12))
        p,rr=net(bi,bl,qi,ql)
        loss=F.cross_entropy(p,y)
        if a.arm in ("role","direct","bottleneck"):
            loss=loss+.45*F.cross_entropy(rr.flatten(0,1),t.flatten(),ignore_index=-100)
        opt.zero_grad();loss.backward();opt.step()
    net.eval();result={}
    with torch.inference_mode():
        for k,rows in sets.items():
            m=Counter()
            for i in range(0,len(rows),24):
                bi,bl,qi,ql,y,t=batch(rows[i:i+24]);p,rr=net(bi,bl,qi,ql)
                good=(p.argmax(-1)==y)
                m["groups"]+=len(y)//3;m["full_groups"]+=int(good.reshape(-1,3).all(1).sum())
                m["questions"]+=len(y);m["correct"]+=int(good.sum())
                mask=t!=-100
                m["token_role_correct"]+=int((rr.argmax(-1)[mask]==t[mask]).sum())
                m["token_roles"]+=int(mask.sum())
                for j in range(3):m[f"correct_{j}"]+=int((good&(y==j)).sum())
            result[k]=m
    w=a.out.with_suffix(".pt");tmp=w.with_suffix(".partial")
    torch.save(dict(model=net.state_dict(),vocabulary=vocab,seed=a.seed,arm=a.arm),tmp);tmp.replace(w)
    return dict(arm=a.arm,seed=a.seed,metrics=result,initialization_sha256=check,
                parameters=sum(x.numel() for x in net.parameters()),weight_sha256=sha256(w.read_bytes()).hexdigest())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--threads",required=True,type=int,choices=(1,))
    p.add_argument("--out",required=True,type=Path);p.add_argument("--arm",choices=("base","role"));p.add_argument("--seed",type=int,choices=(37,83))
    a=p.parse_args()
    d={k:build(k,n,s) for k,n,s in (("fit",420,22231),("anchor",100,22237),("syntax",100,22241))}
    g=[{x[0] for x in rows} for rows in d.values()];assert all(not(x&y) for i,x in enumerate(g) for y in g[i+1:])
    seals={k:sha256(json.dumps(r).encode()).hexdigest() for k,r in d.items()}
    if not a.arm:atomic(a.out,dict(admitted=True,seals=seals,groups={k:len(r) for k,r in d.items()}));raise SystemExit
    assert seals==read(a.out.with_name("v222-transfer-seal.json"))["seals"]
    atomic(a.out,dict(seals=seals,**score(a,d)))
