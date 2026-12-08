"""Matched training intervention: diversify questions or stories, not both."""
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
from train_fraction_focus import FocusRouter,extend,checksums
from train_fraction_word_router import ADD,SUB,REJECT,packed,words,vocabulary

STEPS=1080
CLASSES=("combine","compare","scope","multiply")
PATTERNS={
 ADD:(
    "how much did {a} and {b} have in total?",
    "what is the sum of the two amounts?",
    "report the combined quantity, not the difference.",
    "how much did both people have together?",
    "if their measurements were pooled, what reading would result?",
    "give the combined amount but do not calculate how much more {a} had.",
    "what total do we get if we merge both shares?",
    "measure both portions as one amount; what does that give?",
    "set aside the difference from {b} to {a}; give the combined amount."
 ),
 SUB:(
    "what is the amount for {a} minus the amount for {b}?",
    "how much more did {a} have than {b}?",
    "report the difference from {b} to {a}, not the total.",
    "give the amount for {a} after removing an amount equal to {b}'s.",
    "when changing from {b}'s amount to {a}'s, what signed change is measured?",
    "find the excess held by {a} over {b}; do not report the combined amount.",
    "give the rise from {b} to {a}, which could be negative.",
    "how would the measurement change if {b}'s were replaced with {a}'s?",
    "set aside the combined amount; give the difference from {b} to {a}."
 ),
 REJECT:(
    "how many times the amount for {a} is the amount for {b}?",
    "find the product of their two amounts.",
    "report their factor, not their sum or difference.",
    "is the amount for {a} approximately double that for {b}?",
    "how many of {b}'s portions would fit into {a}'s?",
    "as a multiple of {b}'s measurement, what is {a}'s measurement?",
    "what would the product be rather than the combined measurement?",
    "judge whether they are about twice as far apart as expected; do not give a sum."
 )
}
# Story-only alternatives never reveal the operation. Quantity IDs remain in mention order.
STORY=(
    "{a} had <q0> {u}. {b} had <q1> {v}.",
    "{a} recorded <q0> {u}, and {b} recorded <q1> {v}.",
    "the entry for {a} reads <q0> {u}. beside it, {b}'s entry reads <q1> {v}.",
    "both measured their own portions; {a} measured <q0> {u} and {b} measured <q1> {v}.",
    "the first note shows <q0> {u} for {a}. another note gives <q1> {v} for {b}.",
    "after checking the gauge the portion attributed to {a} was <q0> {u}; the portion for {b} was <q1> {v}.",
    "on the receipt read the stored reading for {a}: <q0> {u}. the next line lists {b}: <q1> {v}.",
    "{a}'s weighed value was <q0> {u}. on a separate slip the recorder put <q1> {v} next to {b}."
)
SUFFIX=("","Explain your choice.","Show your method and check the result.")
UNITS=("liters","yards","grams","cups","pounds","meters")


def assemble(rng,category,story_idx,q_idx,order=None,scope=None,post=None):
    swapped=int(rng.integers(2));first,second=("<b>","<a>") if swapped else ("<a>","<b>")
    u=UNITS[int(rng.integers(len(UNITS)))]
    v=u
    if category=="scope":
        invalid=(int(rng.integers(2)) if scope is None else scope)
        if invalid==0:v=UNITS[(UNITS.index(u)+1)%len(UNITS)]
    plan={"combine":ADD,"compare":SUB,"multiply":REJECT,"scope":REJECT}[category]
    wants=ADD if category=="scope" else plan
    story=STORY[story_idx].format(a=first,b=second,u=u,v=v)
    if category=="scope" and invalid==1:
        story+=f" <c> had <q2> {u}, which belongs to the same group."
    # Order is intentionally independent of template index and entity surface order.
    orientation=int(rng.integers(2)) if order is None else order
    a,b=(first,second) if orientation==0 else (second,first)
    q=PATTERNS[wants][q_idx].format(a=a,b=b)
    roles=[0,1] if orientation==0 or plan!=SUB else [1,0]
    suffix=SUFFIX[int(rng.integers(len(SUFFIX)))] if post is None else post
    return extend((story+" <break> "+q,plan,roles),suffix)


def vc():
    # Identical allowable vocabulary for both curricula; some terms are never seen in an arm.
    spoken=" ".join(list(STORY[:6])+list(UNITS)+list(SUFFIX)+
                    [q for seq in PATTERNS.values() for q in seq[:6]]+
                    ["<a> <b> <c> <q0> <q1> <q2> <break> which belongs to the same group"])
    names=(set(vocabulary())|set(words(spoken)))-{"<pad>","<unk>"}
    return {x:i for i,x in enumerate(("<pad>","<unk>",*sorted(names)))}


V=vc()


def pack(rows):
    return packed(rows,V)


class Diversity(FocusRouter):
    def __init__(self):
        super().__init__("focus")
        self.emb=nn.Embedding(len(V),48,padding_idx=0)


def freeze_panels():
    out={}
    for group,slo,shi,qlo,qhi,s in (
        ("familiar_new_instances",0,2,0,2,827480),
        ("new_stories",6,8,0,2,827481),
        ("new_questions",0,2,6,8,827482),
        ("both_new",6,8,6,8,827483),
    ):
        rng=np.random.default_rng(s);rows=[]
        for j in range(768):
            ca=CLASSES[j%4]
            rows.append(assemble(rng,ca,int(rng.integers(slo,shi)),int(rng.integers(qlo,qhi))))
        out[group]=rows
    base=np.random.default_rng(827484)
    pairs=[]
    for i in range(192):
        seed=int(base.integers(2**30))
        a,b=[assemble(np.random.default_rng(seed),"compare",i%2,6+i%2,order=k) for k in (0,1)]
        pairs += [a,b]
    out["unseen_signed_twins"]=pairs
    opposite=[]
    for i in range(192):
        seed=int(base.integers(2**30))
        opposite.extend(assemble(np.random.default_rng(seed),tag,i%2,8,order=i%2) for tag in ("combine","compare"))
    out["negated_operation_twins"]=opposite
    return out


def batch(raw):
    return *pack([r[:3] for r in raw]),torch.tensor([r[3] for r in raw])


@torch.inference_mode()
def measure(m,data,twins=False):
    x,p,n,y,r,f=batch(data);k,z,c=m.details(x,p,n)
    op=k.argmax(1);roles=z.argmax(2)
    yes=op.eq(y)&torch.where(y.eq(ADD),roles[:,0].ne(roles[:,1]),torch.where(y.eq(SUB),roles.eq(r).all(1),True))
    return dict(n=len(data),joint=int(yes.sum()),operation=int(op.eq(y).sum()),
             addition=int((yes&y.eq(ADD)).sum()),subtraction=int((yes&y.eq(SUB)).sum()),
             rejection_correct=int((yes&y.eq(REJECT)).sum()),rejection_total=int(y.eq(REJECT).sum()),
             false_rejections=int((op.eq(REJECT)&y.ne(REJECT)).sum()),
             paired_correct=int(yes.reshape(-1,2).all(1).sum()) if twins else None,
             focus=int(c.argmax(1).eq(f).sum()),seal=checksums(data))


def fit(c):
    torch.set_num_threads(c.threads);torch.set_num_interop_threads(1);torch.manual_seed(c.seed)
    m=Diversity();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    cfg=dict(version=1,seed=c.seed,arm=c.arm,steps=STEPS,params=sum(z.numel() for z in m.parameters()),
        vocabulary_sha256=sha256(json.dumps(V,sort_keys=True).encode()).hexdigest(),
        init_sha256=sha256(b"".join(x.detach().numpy().tobytes() for x in m.parameters())).hexdigest())
    c.out.mkdir(parents=True,exist_ok=True);cp=c.out/"resume.pt";old=0;hist=[]
    if c.resume:
        d=torch.load(cp,weights_only=True,map_location="cpu")
        if d["contract"]!=cfg or not 1<=d["step"]<=STEPS:raise ValueError("wrong checkpoint")
        m.load_state_dict(d["model"]);opt.load_state_dict(d["optimizer"]);old=d["step"];hist=d["history"]
    elif cp.exists():raise FileExistsError(cp)
    t,cpu=perf_counter(),process_time()
    for step in range(old+1,STEPS+1):
        rng=np.random.default_rng(np.random.SeedSequence([827401,c.seed,step]))
        raw=[]
        for i in range(48):
            both=int(rng.integers(2));extra=int(rng.integers(6));same=int(rng.integers(2))
            if both==0:
                s,q=extra,same
                if c.arm=="question":s,q=same,extra
            else:
                s,q=extra%2,same
            raw.append(assemble(rng,CLASSES[i%4],s,q))
        x,p,n,y,r,f=batch(raw);a,b,z=m.details(x,p,n);valid=y!=REJECT
        loss=F.cross_entropy(a,y)+.45*F.cross_entropy(b[valid].reshape(-1,2),r[valid].flatten())+.35*F.cross_entropy(z,f)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
        if step%108==0:
            hist.append(dict(step=step,loss=float(loss.detach())))
            save(cp,dict(step=step,model=m.state_dict(),optimizer=opt.state_dict(),contract=cfg,history=hist))
    rs={k:measure(m.eval(),rows,twins=k.endswith("_twins")) for k,rows in freeze_panels().items()}
    w=c.out/"weights.npz";tmp=w.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:x.detach().numpy() for k,x in m.state_dict().items()})
    tmp.replace(w)
    out=dict(config=cfg,results=rs,history=hist,weights_sha256=sha256(w.read_bytes()).hexdigest(),
             wall_seconds=perf_counter()-t,cpu_seconds=process_time()-cpu)
    tmp=c.out/"result.tmp";tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n");tmp.replace(c.out/"result.json")
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(37,83));p.add_argument("--arm",choices=("story","question"));p.add_argument("--out",type=Path)
    p.add_argument("--threads",type=int,default=2);p.add_argument("--resume",action="store_true");p.add_argument("--print-seals",action="store_true")
    c=p.parse_args()
    if c.print_seals:print(json.dumps({k:checksums(row) for k,row in freeze_panels().items()},indent=2))
    elif None in (c.seed,c.arm,c.out):p.error("seed, arm, out required")
    else:fit(c)
