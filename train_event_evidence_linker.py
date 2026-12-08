"""Matched CPU byte event linker: supervised evidence versus a latent control."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter,process_time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from learned_arithmetic_chain import save


SCHEMA="vm-event-evidence-linker-v1"
MAX_EVENTS=8
MAX_EVENT_BYTES=256
MAX_QUERY_BYTES=192
ARMS=("control","evidence")


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def _exact_state(a,b):
    if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):
        return isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict) and isinstance(b,dict):
        return a.keys()==b.keys() and all(_exact_state(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)) and isinstance(b,type(a)):
        return len(a)==len(b) and all(_exact_state(x,y) for x,y in zip(a,b,strict=True))
    return type(a) is type(b) and a==b


def _validate(r):
    story,query,events=r["story"],r["query"],r["events"]
    if (not isinstance(story,str) or not isinstance(query,str) or not story.strip()
            or not query.strip() or len(story.encode())>2048 or len(query.encode())>MAX_QUERY_BYTES
            or not isinstance(events,list) or not 2<=len(events)<=MAX_EVENTS):
        raise ValueError("invalid event row bounds")
    prior=[]; texts={}; ids=[]
    for e in events:
        key=e["id"]; a,b=e["start"],e["end"]
        if (type(key) not in (str,int) or key in texts or type(a) is not int or type(b) is not int
                or not 0<=a<b<=len(story) or any(a<j and b>i for i,j in prior)):
            raise ValueError("nonunique or overlapping event spans")
        text=story[a:b]
        if not text.strip() or len(text.encode())>MAX_EVENT_BYTES or "text" in e and e["text"]!=text:
            raise ValueError("invalid event surface")
        ids.append(key);texts[key]=text;prior.append((a,b))
    gold=r["gold_event"]
    if gold is not None and (type(gold) not in (str,int) or gold not in texts):
        raise ValueError("invalid gold ID")
    return query,[texts[k] for k in ids],ids,-100 if gold is None else ids.index(gold)


def _row(surfaces,query,target):
    events=[];offset=0
    for i,txt in enumerate(surfaces):
        events.append(dict(id=f"c{i}",start=offset,end=offset+len(txt)))
        offset+=len(txt)+1
    return dict(story=" ".join(surfaces),query=query,events=events,
                gold_event=None if target is None else events[target]["id"])


# Original training prose; explicit metadata is never returned as input.
NAMES=("Ash","Briar","Cedar","Dale","Eden","Fern","Gale","Hale","Iris","Jules","Kai",
       "Lake","Milo","Nell","Orin","Pax","Quill","Reed","Sage","Tess","Vale","Wren","Yale","Zed")
ITEMS=("tiles","cards","labels","bottles","tickets","pages","beads","crates","ribbons","packs","bolts","mats")
ACTION=(
  (("sorted","grouped","organized"),("sort","group","organize")),
  (("delivered","dropped off","brought"),("deliver","drop off","bring")),
  (("painted","colored","decorated"),("paint","color","decorate")),
  (("counted","tallied","recorded"),("count","tally","record")),
  (("packed","boxed","put away"),("pack","box","put away")),
  (("checked","inspected","examined"),("check","inspect","examine")),
  (("printed","produced","made"),("print","produce","make")),
  (("borrowed","checked out","took on loan"),("borrow","check out","take on loan")),
)
SCENES=("Before lunch,","At opening,","In the afternoon,","During the first shift,","After the bell,","On Friday,")
QUESTIONS=("How many {item} did {name} {action}?",
           "What was the number of {item} that {name} did {action}?",
           "For {name}, how many {item} did they {action}?")
# Alternative word orders deliberately keep the same fact structure.
FACTS=("{name} {action} {n} {item}.","{place} {name} {action} {n} {item}.",
       "{n} {item} were what {name} {action}.","In the log, {name} {action} {n} {item}.")


def training_data(seed,n=800):
    rng=np.random.default_rng(np.random.SeedSequence([291542,seed]))
    result=[]
    for j in range(n):
        item=ITEMS[int(rng.integers(len(ITEMS)))]
        people=rng.choice(NAMES,size=4,replace=False).tolist()
        acts=rng.choice(len(ACTION),size=4,replace=False).tolist()
        amount=int(rng.integers(2,30))
        facts=[]
        # Cross entity and action: same person and same action distractors,
        # frequently with the exact same quantity as the correct event.
        for k,(p,a) in enumerate(((0,0),(1,0),(0,1),(2,2))):
            if k>=2 and rng.random()<.2:
                break
            n0=amount if k==0 or rng.random()<.6 else int(rng.integers(2,30))
            wording=ACTION[acts[a]][0][int(rng.integers(3))]
            s=FACTS[int(rng.integers(len(FACTS)))].format(
                name=people[p],action=wording,n=n0,item=item,place=SCENES[int(rng.integers(len(SCENES)))])
            facts.append((p,a,s))
        mode=j%9
        if mode<6:
            key=facts[int(rng.integers(len(facts)))][:2]
        elif mode==6:
            key=(3,int(rng.integers(3)))  # known action, absent entity
        elif mode==7:
            key=(0,3) if rng.random()<.5 else (1,1)  # unsupported action or wrong binding
            if any(x[:2]==key for x in facts):
                key=(2,3)
        else:
            key=facts[int(rng.integers(len(facts)))][:2]
            wording=ACTION[acts[key[1]]][0][int(rng.integers(3))]
            duplicate=f'At another time, {people[key[0]]} {wording} {int(rng.integers(2,30))} {item}.'
            facts.append((*key,duplicate))  # unspecified which occurrence: NULL
        order=rng.permutation(len(facts))
        surf=[facts[i][2] for i in order]
        targets=[k for k,i in enumerate(order) if facts[i][:2]==key]
        action=ACTION[acts[key[1]]][1][int(rng.integers(3))]
        query=QUESTIONS[int(rng.integers(len(QUESTIONS)))].format(item=item,name=people[key[0]],action=action)
        role_targets=[(int(facts[i][0]==key[0]),int(facts[i][1]==key[1])) for i in order]
        result.append((*_validate(_row(surf,query,targets[0] if len(targets)==1 else None)),role_targets))
    return result


def batch(rows):
    qs,es,_,ys=zip(*(r[:4] for r in rows),strict=True)
    qe=[q.encode() for q in qs]
    ee=[[e.encode() for e in seq] for seq in es]
    qlen=max(map(len,qe));elen=max(len(e) for seq in ee for e in seq)
    m=max(map(len,ee))
    q=np.zeros((len(rows),qlen),dtype=np.int64)
    e=np.zeros((len(rows),m,elen),dtype=np.int64)
    live=np.zeros((len(rows),m),dtype=bool)
    for i,z in enumerate(qe):
        q[i,:len(z)]=np.frombuffer(z,dtype=np.uint8).astype(np.int64)+1
    for i,seq in enumerate(ee):
        for j,z in enumerate(seq):
            e[i,j,:len(z)]=np.frombuffer(z,dtype=np.uint8).astype(np.int64)+1
            live[i,j]=True
    return tuple(torch.from_numpy(x) for x in (q,e,live,np.asarray(ys,dtype=np.int64)))


class Linker(nn.Module):
    def __init__(self):
        super().__init__()
        # Complete UTF-8 byte alphabet, no generic UNK or hash collisions.
        self.byte=nn.Embedding(257,16,padding_idx=0)
        self.local=nn.Conv1d(16,20,3,padding=1)
        self.wide=nn.Conv1d(16,16,7,padding=3)
        self.project=nn.Sequential(nn.Linear(72,32),nn.GELU())
        self.link=nn.Sequential(nn.Linear(128,36),nn.GELU(),nn.Linear(36,1))
        self.support=nn.Sequential(nn.Linear(130,32),nn.GELU(),nn.Linear(32,1))
        self.roles=nn.Linear(128,2)

    def encode(self,x):
        valid=x.ne(0)[:,None]
        h=self.byte(x).transpose(1,2)
        v=torch.cat((self.local(h),self.wide(h)),1)
        mean=(v*valid).sum(2)/valid.sum(2).clamp_min(1)
        peak=v.masked_fill(~valid,-1e4).amax(2)
        peak=torch.where(valid.any(2),peak,0.)
        return self.project(torch.cat((mean,peak),1))

    @staticmethod
    def interaction(q,e):
        return torch.cat((q,e,q*e,(q-e).abs()),-1)

    def forward(self,q,e,live):
        n,m,_=e.shape
        qu=self.encode(q)
        ev=self.encode(e.flatten(0,1)).view(n,m,-1)
        pair=self.interaction(qu[:,None].expand_as(ev),ev)
        logits=self.link(pair).squeeze(-1)
        logits=logits.masked_fill(~live,-1e4)
        attn=logits.softmax(1)
        pooled=torch.einsum("bm,bmd->bd",attn,ev)
        features=torch.cat((self.interaction(qu,pooled),attn.amax(1,keepdim=True),
                            live.sum(1,keepdim=True)/MAX_EVENTS),1)
        scope=self.support(features).squeeze(-1)
        return logits,scope,self.roles(pair)


WORDS=re.compile(r"[a-z]+",re.I | re.ASCII)
STOP=set("a an in at of on that the were was did what when how many for number by to they them their".split())


def lexical(query,events):
    q=set(WORDS.findall(query.lower()))-STOP
    vals=[len(q&(set(WORDS.findall(e.lower()))-STOP)) for e in events]
    best=max(vals)
    return vals.index(best) if best>=2 and vals.count(best)==1 else -100


@torch.inference_mode()
def evaluate(model,rows):
    prepared=[_validate(z) for z in rows]
    records=[]
    for k in range(0,len(rows),32):
        group=prepared[k:k+32]
        q,e,m,y=batch(group)
        links,scope,_=model(q,e,m)
        pred=links.argmax(1).tolist()
        decisions=torch.cat((links,-scope[:,None]),1).argmax(1).tolist()
        for j,(query,events,ids,target) in enumerate(group):
            r=rows[k+j]
            le=lexical(query,events)
            forced=pred[j]
            actual=decisions[j] if decisions[j]<links.shape[1] else -100
            ret=dict(id=r["id"],pair=r.get("pair",r["id"]),gold_event=None if target<0 else ids[target],
                     neural=None if actual<0 else ids[actual],lexical=None if le<0 else ids[le],
                     raw_top_event=ids[forced],scope_logit=float(scope[j]))
            records.append(ret)
    groups={}
    for r in records:
        groups.setdefault(r["pair"],[]).append(r)
    # Optional author-only audit labels, never passed into the model.
    held_values={}
    for r in rows:
        for quantity in r.get("quantities",[]):
            if r.get("gold_quantity") is not None and quantity["id"]==r["gold_quantity"]:
                held_values[r["id"]]=r["story"][quantity["start"]:quantity["end"]].strip()
    agg={}
    for arm in ("neural","lexical"):
        positives=[r for r in records if r["gold_event"] is not None]
        negatives=[r for r in records if r["gold_event"] is None]
        right=lambda r:r[arm]==r["gold_event"]
        pair_g=[p for p in groups.values() if len(p)>1]
        distinct=[p for p in pair_g if all(r["gold_event"] is not None for r in p)]
        equal_value=[p for p in distinct if all(r["id"] in held_values for r in p)
                     and len({held_values[r["id"]] for r in p})==1]
        agg[arm]=dict(exact=sum(map(right,records)),rows=len(records),positive_exact=sum(map(right,positives)),
                      positive_rows=len(positives),unsupported_false_accepts=sum(not right(r) for r in negatives),
                      unsupported_rows=len(negatives),pairs_exact=sum(all(map(right,p)) for p in pair_g),
                      pairs=len(pair_g),positive_pairs_exact=sum(all(map(right,p)) for p in distinct),
                      positive_pairs=len(distinct),same_literal_pairs=len(equal_value),
                      same_literal_pairs_exact=sum(all(map(right,p)) for p in equal_value),
                      supported_scope_hits=sum(r[arm] is not None for r in positives))
    return dict(records=records,summary=agg,
                raw_support_link_correct=sum(r["gold_event"] is not None and
                                             r["gold_event"]==r["raw_top_event"] for r in records))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture",type=Path,required=True)
    p.add_argument("--fixture-sha256",required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--steps",type=int,default=320)
    p.add_argument("--threads",type=int,choices=(1,),default=1)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=500 or a.fixture.stat().st_size>256*1024 or digest(a.fixture)!=a.fixture_sha256:
        p.error("fixture digest or bounded fit contract differs")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    model=Linker()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0025)
    train=training_data(a.seed)
    contract=dict(schema=SCHEMA,seed=a.seed,arm=a.arm,steps=a.steps,threads=1,batch=24,
                  fixture_sha256=a.fixture_sha256,code_sha256=digest(Path(__file__)),
                  train_sha256=sha256(json.dumps(train,ensure_ascii=False,separators=(",",":")).encode()).hexdigest(),
                  parameters=sum(x.numel() for x in model.parameters()),aux_weight=.7)
    a.out.mkdir(parents=True,exist_ok=True)
    ck=a.out/"checkpoint.pt"
    start=0;history=[]
    if a.resume:
        z=torch.load(ck,weights_only=True,map_location="cpu")
        if z["contract"]!=contract or not 0<z["step"]<=a.steps:
            p.error("resume contract differs")
        model.load_state_dict(z["model"]);optimizer.load_state_dict(z["optimizer"])
        start=z["step"];history=z["history"]
    elif ck.exists():
        p.error("existing checkpoint requires --resume")
    t,cpu=perf_counter(),process_time()
    model.train()
    scope_loss_total=link_loss_total=0.;count=0
    for step in range(start+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([94023,a.seed,step]))
        examples=[train[i] for i in rng.integers(0,len(train),24)]
        q,e,m,y=batch(examples)
        logits,scope,roles=model(q,e,m)
        targets=torch.where(y<0,logits.shape[1],y)
        sl=F.cross_entropy(torch.cat((logits,-scope[:,None]),1),targets)
        role=torch.zeros_like(roles)
        for i,z in enumerate(examples):
            role[i,:len(z[4])]=torch.tensor(z[4],dtype=roles.dtype)
        el=F.binary_cross_entropy_with_logits(roles[m],role[m])
        loss=sl+(.7 if a.arm=="evidence" else 0.)*el
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        optimizer.step()
        scope_loss_total+=float(sl.detach());link_loss_total+=float(el.detach());count+=1
        if step%40==0 or step==a.steps:
            history.append(dict(step=step,root_event_null_loss=scope_loss_total/count,
                                auxiliary_actor_action_loss=link_loss_total/count))
            save(ck,dict(step=step,contract=contract,history=history,model=model.state_dict(),optimizer=optimizer.state_dict()))
            scope_loss_total=link_loss_total=0.;count=0
    fit_wall,fit_cpu=perf_counter()-t,process_time()-cpu
    w=a.out/"weights.npz"
    with w.with_suffix(".tmp").open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(contract,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    w.with_suffix(".tmp").replace(w)
    readback=torch.load(ck,map_location="cpu",weights_only=True)
    if (readback["contract"]!=contract or readback["step"]!=a.steps or readback["history"]!=history
            or not _exact_state(readback["model"],model.state_dict())
            or not _exact_state(readback["optimizer"],optimizer.state_dict())):
        raise ValueError("checkpoint readback mismatch")
    with np.load(w,allow_pickle=False) as z:
        if json.loads(str(z["metadata"]))!=contract or any(
                not np.array_equal(z[k],v.detach().numpy()) for k,v in model.state_dict().items()):
            raise ValueError("public weights readback mismatch")

    # The holdout bytes are never used by training_data(), batch selection or fit.
    if digest(a.fixture)!=a.fixture_sha256:
        p.error("holdout bytes changed before evaluation")
    panel=json.loads(a.fixture.read_text())
    rows=panel["rows"] if isinstance(panel,dict) else panel
    if not isinstance(rows,list) or not 1<=len(rows)<=128 or len({x["id"] for x in rows})!=len(rows):
        p.error("invalid held inventory")
    t,cpu=perf_counter(),process_time()
    result=evaluate(model.eval(),rows)
    held_wall,held_cpu=perf_counter()-t,process_time()-cpu
    output=dict(config=contract,history=history,starting_step=start,weights_sha256=digest(w),
                checkpoint_sha256=digest(ck),fit_wall_seconds=fit_wall,fit_cpu_seconds=fit_cpu,
                held_wall_seconds=held_wall,held_cpu_seconds=held_cpu,
                wall_seconds=fit_wall+held_wall,cpu_seconds=fit_cpu+held_cpu,
                checkpoint_readback=dict(step=readback["step"],actual_weights_exact=True,
                                         optimizer_tensors_exact=True,public_weights_exact=True),
                results=result)
    tmp=a.out/"result.tmp"
    tmp.write_text(json.dumps(output,sort_keys=True,indent=2,allow_nan=False)+"\n")
    tmp.replace(a.out/"result.json")
    print(json.dumps(dict(config=contract,results=result["summary"],fit_cpu_seconds=fit_cpu),sort_keys=True))


if __name__=="__main__":
    main()
