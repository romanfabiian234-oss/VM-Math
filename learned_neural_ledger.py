"""Predict relevant signed events and execute them with learned arithmetic."""
import argparse
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_neural_plan_execution import arithmetic
from batched_neural_math import step_all
from binding_panel import NAME_BANKS,split_words
from learned_arithmetic_chain import save
from learned_division_selector import Ranker
from neural_ledger_panel import ledger_pairs,quantities,seal
from train_factor_planner import encode_packed

BANK=18
WIN=9


CATEGORIES=tuple(f"<entity{i}>" for i in range(4))
FIXTURE_NAMES=set().union(*map(set,NAME_BANKS))


def vocabulary(data,*,reserve_entities=False):
    words={w for pair in data for row in pair for w in split_words(row.body)+split_words(row.ask)}
    wanted=["<pad>","<unk>",*sorted(w for w in words if not w.isdigit()),"<num>"]
    return wanted+list(CATEGORIES) if reserve_entities else wanted


def batch(rows,vocab,*,canonical_names=False):
    index={w:i for i,w in enumerate(vocab)}
    text=[(split_words(r.body),split_words(r.ask)) for r in rows]
    n=max(1+len(a)+len(b) for a,b in text)
    tok=np.zeros((len(rows),n),np.int64)
    ids=np.zeros_like(tok)
    ask=np.zeros((len(rows),n),bool)
    pos=np.zeros((len(rows),BANK),np.int64)
    valid=np.zeros((len(rows),BANK),bool)
    gold=np.full((len(rows),BANK),-100,np.int64)
    for j,(a,b) in enumerate(text):
        words=[".",*a,*b]
        values={}
        locals_={}
        if canonical_names:
            for word in a:
                if word in FIXTURE_NAMES and word not in locals_:
                    locals_[word]=CATEGORIES[len(locals_)]
        for k,w in enumerate(words):
            value="<num>" if w.isdigit() else locals_.get(w,w)
            tok[j,k]=index.get(value,1)
            ids[j,k]=0 if w.isdigit() else values.setdefault(w,1+len(values))
        ask[j,1+len(a):len(words)]=True
        numerals=[i+1 for i,w in enumerate(a) if w.isdigit()]
        if not 1<=len(numerals)<=BANK or len(numerals)!=len(rows[j].signs):
            raise ValueError("invalid event bank")
        pos[j,:len(numerals)]=numerals
        valid[j,:len(numerals)]=True
        gold[j,:len(numerals)]=np.asarray(rows[j].signs)+1
    return tuple(torch.from_numpy(z) for z in (tok,ids,ask,pos,valid,gold))


def role_targets(rows,width):
    """Supervision isolated from input packing and from inference."""
    labels=torch.full((len(rows),width),-100,dtype=torch.long)
    for i,row in enumerate(rows):
        j=0
        candidates=0
        for offset,w in enumerate(split_words(row.body),1):
            source,dest=row.roles[j]
            if w==source:
                labels[i,offset]=0
                candidates+=1
            elif w==dest:
                labels[i,offset]=1
                candidates+=1
            if w==".":
                if candidates!=(1 if dest is None else 2):
                    raise ValueError("unmatched generated role mentions")
                j+=1
                candidates=0
        if j!=len(row.roles):
            raise ValueError("unmatched generated events")
    return labels,torch.tensor([r.intent for r in rows],dtype=torch.long)


class SignLedger(nn.Module):
    def __init__(self,n,contextual,d=64,*,role_heads=False):
        super().__init__()
        self.contextual=contextual
        self.emb=nn.Embedding(n,d,padding_idx=0)
        self.encoder=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.w=nn.Linear(d,d,bias=False)
        self.q=nn.Linear(d,d,bias=False)
        self.query_flag=nn.Parameter(torch.zeros(d))
        self.echo=nn.Parameter(torch.zeros(()))
        self.context=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.event=nn.Sequential(nn.Linear(3*d,d),nn.GELU(),nn.Linear(d,d))
        self.head=nn.Linear(d,3)
        if role_heads:
            self.role_head=nn.Linear(d,2)
            self.intent_head=nn.Linear(d,3)

    def forward(self,tok,ids,ask,pos,visible,*,return_roles=False):
        n=tok.shape[1]
        state,_=encode_packed(self.encoder,self.emb(tok)+ask[:,:,None]*self.query_flag,tok)
        ids_b=torch.arange(len(tok))[:,None,None]
        offsets=torch.arange(-WIN,WIN+1)
        idx=pos[:,:,None]+offsets
        safe=idx.clamp(0,n-1)
        neighbors=state[ids_b,safe]
        sim=torch.einsum("bmwd,bqd->bmwq",self.w(neighbors),self.q(state))/8.
        same=(ids[ids_b,safe][:,:,:,None]==ids[:,None,None,:])&(ids[:,None,None,:]!=0)
        sim=(sim+same*self.echo).masked_fill(~ask[:,None,None,:],-1e4)
        question=torch.einsum("bmwq,bqd->bmwd",sim.softmax(-1),state)
        active=((safe==idx)&tok[ids_b,safe].ne(0))[:,:,:,None]
        attended=(question*active).sum(2)/active.sum(2).clamp_min(1)
        near=(neighbors*active).sum(2)/active.sum(2).clamp_min(1)
        instant=state[ids_b.squeeze(-1),pos]
        events=self.event(torch.cat((instant,near,attended),-1))
        if self.contextual:
            summary,_=encode_packed(self.context,events,visible)
            events=events+summary
        signs=self.head(events)
        if not return_roles:
            return signs
        question=(state*ask[:,:,None]).sum(1)/ask.sum(1,keepdim=True).clamp_min(1)
        return signs,self.role_head(state),self.intent_head(question)


@torch.no_grad()
def infer_amounts(core,division,rows,signs):
    # Build the inferred accounting trace (not reference labels). A canonical
    # addition-first traversal avoids artificial negative intermediate states.
    paths=[]
    for r,s in zip(rows,signs,strict=True):
        values=quantities(r)
        routes=[(0,Q(x)) for x,k in zip(values,s) if k==1]+[(1,Q(x)) for x,k in zip(values,s) if k==-1]
        paths.append(routes)
    actual=[Q(0)]*len(rows)
    for step in range(max(map(len,paths))):
        ids=[j for j,t in enumerate(paths) if len(t)>step and actual[j] is not None]
        moves=[(paths[j][step][0],actual[j],paths[j][step][1]) for j in ids]
        for j,v in zip(ids,step_all(core,division,moves),strict=True):
            actual[j]=v
    return actual


@torch.no_grad()
def score(net,pairs,vocab,core,division,*,canonical_names=False,diagnose=False,pair_outcomes=None):
    total=Counter(pairs=len(pairs),rows=2*len(pairs))
    for k in range(0,len(pairs),24):
        rows=[r for pair in pairs[k:k+24] for r in pair]
        x=batch(rows,vocab,canonical_names=canonical_names)
        if diagnose:
            pred,mention,intent=net(*x[:-1],return_roles=True)
            gm,gi=role_targets(rows,x[0].shape[1])
            selected=gm.ne(-100)
            for role in (0,1):
                subset=gm.eq(role)
                total.update({f"role_{role}_count":int(subset.sum()),
                              f"role_{role}_correct":int(((mention.argmax(-1)==gm)&subset).sum())})
            for mode in range(3):
                subset=gi.eq(mode)
                total.update({f"intent_{mode}_count":int(subset.sum()),
                              f"intent_{mode}_correct":int(((intent.argmax(-1)==gi)&subset).sum())})
            total.update(role_mentions=int(selected.sum()),
                         role_correct=int(((mention.argmax(-1)==gm)&selected).sum()),
                         intent_correct=int((intent.argmax(-1)==gi).sum()))
        else:
            pred=net(*x[:-1])
        p=pred.argmax(-1)
        valid=x[-2]
        aligned=(p==x[-1])|~valid
        both=aligned.all(1)
        answers=infer_amounts(core,division,rows,(p-1).tolist())
        ok=[y==r.answer for r,y in zip(rows,answers,strict=True)]
        if pair_outcomes is not None:
            pair_outcomes.extend(a and b for a,b in zip(ok[::2],ok[1::2],strict=True))
        total.update(event_count=int(valid.sum()),event_sign=int((aligned&valid).sum()),
                     sign_plan=int(both.sum()),sign_pairs=int((both[::2]&both[1::2]).sum()),
                     answers=sum(ok),answer_pairs=sum(a and b for a,b in zip(ok[::2],ok[1::2],strict=True)),
                     neural_refused=sum(v is None for v in answers))
    return total


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    original_train=ledger_pairs(345182,4000,(3,4,5,6),diverse=a.lexical)
    train=original_train
    if a.paraphrase_study:
        from ledger_paraphrase import paraphrase_training
        train=paraphrase_training(original_train,a.paraphrase_study)
    test={"new_problems":ledger_pairs(92641,320,(3,4,5,6)),
          "both_lexical_shifts":ledger_pairs(92641,320,(3,4,5,6),names=True,phrases=True),
          "longer":ledger_pairs(92589,320,(9,10,11,12)),
          "longer_and_new_words":ledger_pairs(92589,320,(9,10,11,12),names=True,phrases=True)}
    if a.lexical:
        test.update(new_names=ledger_pairs(92641,320,(3,4,5,6),names=True),
                    new_phrases=ledger_pairs(92641,320,(3,4,5,6),phrases=True))
    if a.factor_study:
        test.update(fresh_recomposition=ledger_pairs(
            66213,320,(3,4,5,6),names=True,phrases=True,structural=True,matched_atoms=True,recomposed=True),
            long_fresh_recomposition=ledger_pairs(
            66214,320,(9,10,11,12),names=True,phrases=True,structural=True,matched_atoms=True,recomposed=True))
    if a.role_study:
        test.update(structural=ledger_pairs(18267,320,(3,4,5,6),names=True,phrases=True,structural=True),
                    long_structural=ledger_pairs(51298,320,(9,10,11,12),names=True,phrases=True,structural=True))
    seen={p[0].body for p in train}
    if any(seen.intersection(p[0].body for p in q) for q in test.values()):
        raise ValueError("train/evaluation overlap")
    voc=vocabulary(original_train,reserve_entities=a.lexical)
    if a.paraphrase_study and set(vocabulary(train,reserve_entities=a.lexical))-set(voc):
        raise ValueError("paraphrase unexpectedly changed the vocabulary")
    if a.factor_study:
        from factored_neural_ledger import FactoredLedger
        net=FactoredLedger(voc,a.factor_study=="factor")
        lookup=set(voc)|FIXTURE_NAMES
        for k in ("fresh_recomposition","long_fresh_recomposition"):
            if any(x not in lookup and not x.isdigit() for pair in test[k] for r in pair
                   for x in split_words(r.body+" "+r.ask)):
                raise ValueError("unmatched vocabulary in known-atom panel")
    else:
        net=SignLedger(len(voc),a.mode=="contextual",role_heads=a.role_study)
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    cfg=dict(mode=a.mode,seed=a.seed,batch=a.batch,version=1,training_panel=seal(train))
    if a.lexical:
        cfg.update(lexical=True,canonical_names=a.canonical_names)
    if a.role_study:
        cfg.update(role_study=a.role_study,aux_weight=.35 if a.role_study=="aux" else 0)
    if a.factor_study:
        cfg.update(factor_study=a.factor_study)
    if a.paraphrase_study:
        cfg.update(paraphrase_study=a.paraphrase_study)
    a.out.mkdir(parents=True,exist_ok=True)
    loc=a.out/"resume.pt"
    start_step=0
    h=[]
    if a.resume:
        old=torch.load(loc,weights_only=True,map_location="cpu")
        if old["contract"]!=cfg or not 0<old["step"]<=a.steps:
            raise ValueError("incompatible ledger continuation")
        net.load_state_dict(old["model"],strict=True)
        opt.load_state_dict(old["optimizer"])
        h=old["history"]
        start_step=old["step"]
    elif loc.exists():
        raise FileExistsError(loc)
    start,cs=time.perf_counter(),time.process_time()
    for j in range(start_step+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([97581,a.seed,j]))
        rows=[row for ix in rng.integers(0,len(train),a.batch//2) for row in train[ix]]
        x=batch(rows,voc,canonical_names=a.canonical_names)
        if a.role_study=="aux":
            raw,mentions,intents=net(*x[:-1],return_roles=True)
            ml,il=role_targets(rows,x[0].shape[1])
            aux_loss=F.cross_entropy(mentions.flatten(0,1),ml.flatten())+F.cross_entropy(intents,il)
        else:
            raw=net(*x[:-1])
        loss=F.cross_entropy(raw.flatten(0,1),x[-1].flatten(),weight=raw.new_tensor([1.6,.55,1.35]))
        if a.role_study=="aux":
            loss=loss+cfg["aux_weight"]*aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.0)
        opt.step()
        if j%100==0 or j==a.steps:
            h.append(dict(step=j,loss=float(loss.detach()),echo=float(net.echo.detach())))
            save(loc,dict(step=j,model=net.state_dict(),optimizer=opt.state_dict(),history=h,contract=cfg))
            print(json.dumps(h[-1]),flush=True)
    wall,cpu=time.perf_counter()-start,time.process_time()-cs
    core=arithmetic(a.arithmetic)
    division=Ranker()
    with np.load(a.division,allow_pickle=False) as z:
        meta=json.loads(str(z["metadata"]))
        if meta["base_sha256"]!=sha256(a.arithmetic.read_bytes()).hexdigest():
            raise ValueError("mismatched neural arithmetic")
        division.load_state_dict({"score.weight":torch.from_numpy(z["score.weight"].copy())})
    net.eval()
    metrics={k:dict(panel_sha256=seal(v),**score(net,v,voc,core,division,canonical_names=a.canonical_names,diagnose=a.role_study=="aux")) for k,v in test.items()}
    w=a.out/"weights.npz"
    np.savez_compressed(w,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),vocab=np.asarray(voc),
                       **{k:t.detach().numpy() for k,t in net.state_dict().items()})
    final=dict(config=cfg,training_pairs=len(train),steps=a.steps,starting_step=start_step,metrics=metrics,history=h,
               parameters=sum(x.numel() for x in net.parameters()),wall_seconds=wall,cpu_seconds=cpu,
               peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
               weights_sha256=sha256(w.read_bytes()).hexdigest())
    (a.out/"result.json").write_text(json.dumps(final,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("independent","contextual"),required=True)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--steps",type=int,default=1500)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--batch",type=int,default=24)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--lexical",action="store_true")
    p.add_argument("--paraphrase-study",choices=("question","both"))
    p.add_argument("--factor-study",choices=("shortcut","factor"))
    p.add_argument("--role-study",choices=("control","aux"))
    p.add_argument("--resume",action="store_true")
    p.add_argument("--canonical-names",action="store_true")
    p.add_argument("--arithmetic",type=Path,default=Path("checkpoints/neural-digit37-pairs.npz"))
    p.add_argument("--division",type=Path,default=Path("checkpoints/neural-division-select37.npz"))
    a=p.parse_args()
    if not 1<=a.steps<=4500 or not 1<=a.threads<=4 or not 8<=a.batch<=48 or a.batch%2:
        p.error("local training budget")
    if a.canonical_names and not a.lexical:
        p.error("canonical names require the matched lexical study")
    if a.role_study and not (a.canonical_names and a.mode=="contextual"):
        p.error("role study requires contextual canonical inputs")
    if a.factor_study and a.role_study!="aux":
        p.error("factored comparison requires role supervision for both arms")
    if a.paraphrase_study and a.factor_study!="factor":
        p.error("paraphrase comparison requires the explicit role route")
    run(a)
