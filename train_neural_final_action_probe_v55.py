"""Oracle-prefix diagnostic: learn the final source occurrence, operator and orientation.

An externally supplied correct prefix is an input to every arm. This probe is
not a free-running solver, and it never computes the final arithmetic at runtime.
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
from time import perf_counter, process_time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from neural_gsm8k_two_step_planner import collate as raw_collate
from neural_transfer_story import tokenize
from portable_optimizer import public_model

SCHEMA = "vm-neural-final-action-v55"
ARMS = ("full","no-question","no-text")
OPS = ("add","sub","mul")
WIDTH = 16
VOCAB = 2048
BITS = 31
LIMIT = (1<<BITS)-1
BATCH = 24


def _json(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _sha(s):
    return sha256(s).hexdigest()


def _value(v):
    if type(v) is not int or not -LIMIT <= v <= LIMIT:
        raise ValueError("numeric input outside signed 31 magnitude bits")
    return v


def _row(record, supervised=False):
    prompt = record["prompt"]
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError("expected raw problem prompt")
    words,positions,_,_,_ = tokenize(prompt)
    nums = [_value(int(words[i])) for i in positions]
    if not nums:
        raise ValueError("no physical source numeral")
    prefix = _value(record["prefix_value"])
    if not supervised:
        return prompt, nums, prefix
    i,op,left,depth = (record[k] for k in ("final_number_index","operation","prefix_is_left","depth"))
    if type(i) is not int or not 0<=i<len(nums) or op not in OPS or type(left) is not bool or type(depth) is not int or depth<2:
        raise ValueError("invalid verified final action label")
    return prompt, nums, prefix, (i,OPS.index(op),int(left))


def collate(records,*,arm,supervised=False):
    if arm not in ARMS or not records:
        raise ValueError("invalid final action arm or empty batch")
    rows = [_row(r,supervised=supervised) for r in records]
    x = raw_collate([r[0] for r in rows],arm="ordered")
    x["prefix"] = torch.tensor([r[2] for r in rows],dtype=torch.long)
    values = torch.zeros_like(x["num_pos"])
    for j,r in enumerate(rows):
        values[j,:len(r[1])] = torch.tensor(r[1])
    x["values"] = values
    if arm == "no-question":
        usable = x["mask"] & ~x["question"]
    elif arm == "no-text":
        usable = torch.zeros_like(x["mask"])
    else:
        usable = x["mask"]
    x["lexical"] = usable
    # A withheld question has no dedicated question summary or boundary cue.
    if arm != "full":
        x["question"] = torch.zeros_like(x["question"])
    return x, (torch.tensor([r[3] for r in rows],dtype=torch.long) if supervised else None)


class Model(nn.Module):
    """Same scratch weights and compute graph under each visibility intervention."""
    def __init__(self):
        super().__init__()
        self.word=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.char=nn.Embedding(VOCAB,WIDTH,padding_idx=0)
        self.number=nn.Sequential(nn.Linear(BITS+3,WIDTH),nn.Tanh(),nn.Linear(WIDTH,WIDTH))
        self.encoder=nn.GRU(WIDTH,WIDTH,batch_first=True,bidirectional=True)
        self.pointer=nn.Sequential(nn.Linear(6*WIDTH,WIDTH),nn.Tanh(),nn.Linear(WIDTH,1))
        self.action=nn.Sequential(nn.Linear(7*WIDTH,2*WIDTH),nn.Tanh(),nn.Linear(2*WIDTH,5))

    def _numeric(self, v):
        mag=v.abs()
        powers=torch.arange(BITS-1,-1,-1,device=v.device)
        bits=((mag[...,None]>>powers)&1)
        feature=torch.cat((bits,(v<0)[...,None],(v==0)[...,None],
                           (mag.to(self.number[0].weight.dtype).log1p()/22)[...,None]),-1)
        return self.number(feature.to(self.number[0].weight.dtype))

    def forward(self,words,parts,mask,question,num_pos,num_mask,prefix,values,lexical):
        b,n,k=parts.shape
        sub=F.embedding_bag(parts.reshape(b*n,k),self.char.weight,mode="mean",padding_idx=0).reshape(b,n,WIDTH)
        token=(self.word(words)+sub)*lexical[...,None]
        numeric=self._numeric(values)*num_mask[...,None]
        # Use additive placement, so masked padding never overwrites a real token.
        place=num_pos[...,None].expand(-1,-1,WIDTH)
        token=torch.scatter_add(token,1,place,numeric)
        packed=nn.utils.rnn.pack_padded_sequence(token,mask.sum(-1).cpu(),batch_first=True,enforce_sorted=False)
        enc,_=self.encoder(packed)
        z,_=nn.utils.rnn.pad_packed_sequence(enc,batch_first=True,total_length=n)
        doc=(z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        q=(z*question[...,None]).sum(1)/question.sum(1,keepdim=True).clamp_min(1)
        candidates=z.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        known=self._numeric(prefix)
        features=torch.cat((candidates,numeric,q[:,None].expand_as(candidates),
                            known[:,None].expand_as(numeric)),-1)
        raw=self.pointer(features).squeeze(-1).masked_fill(~num_mask,-1e9)
        p=raw.softmax(-1).masked_fill(~num_mask,0.)
        context=(candidates*p[...,None]).sum(1)
        logits=self.action(torch.cat((doc,q,context,known),-1))
        return dict(pointer_logits=raw,operation_logits=logits[:,:3],prefix_side_logits=logits[:,3:])


def action_loss(output,gold,num_mask):
    names=("pointer_logits","operation_logits","prefix_side_logits")
    if (gold.shape!=(len(num_mask),3) or gold.dtype!=torch.long
            or bool(((gold[:,0]<0)|(gold[:,0]>=num_mask.shape[1])
                     |(gold[:,1]<0)|(gold[:,1]>=len(OPS))|(gold[:,2]<0)|(gold[:,2]>1)).any())
            or not num_mask[torch.arange(len(gold),device=gold.device),gold[:,0]].all()):
        raise ValueError("true final physical source is not in the observed mask")
    if any(output[name].shape!=(len(gold),width) for name,width in zip(names,(num_mask.shape[-1],3,2))):
        raise ValueError("unexpected action head shape")
    losses=[F.cross_entropy(output[k],gold[:,j]) for j,k in enumerate(names)]
    hit=torch.stack([output[k].argmax(-1)==gold[:,j] for j,k in enumerate(names)],-1)
    subtract=gold[:,1]==OPS.index("sub")
    count=dict(exact=int(hit.all(-1).sum()), physical_pointer_exact=int(hit[:,0].sum()),
               operation_exact=int(hit[:,1].sum()), prefix_side_exact=int(hit[:,2].sum()),
               commutative_aware_exact=int((hit[:,:2].all(-1)&(hit[:,2]|~subtract)).sum()),
               subtraction_total=int(subtract.sum()),
               subtraction_side_exact=int((subtract&hit[:,2]).sum()), rows=len(gold))
    return sum(losses)/len(losses),count


def load_model(path):
    weights,cfg=public_model(Path(path))
    if cfg.get("schema")!=SCHEMA or cfg.get("arm") not in ARMS:
        raise ValueError("invalid final action checkpoint")
    m=Model(); m.load_state_dict(weights,strict=True)
    return m.eval(),cfg


@torch.inference_mode()
def score_row(model,row,*,arm):
    x,_=collate([row],arm=arm)
    z=model(**x)
    ptr,op,side=[int(z[k][0].argmax()) for k in ("pointer_logits","operation_logits","prefix_side_logits")]
    return dict(final_number_index=ptr,operation=OPS[op],prefix_is_left=bool(side),
                oracle_prefix_diagnostic=True,
                scores={k:v[0].tolist() for k,v in z.items()})


def training_records(source,*,disjoint_prior_train=False):
    """Pinned official TRAIN only; verified traces supply diagnostic labels."""
    import vm_authentic_final_step_v55 as corpus
    raw=list(corpus.training_rows(source_path=source,limit=127))
    if disjoint_prior_train:
        from vm_authentic_pair_op_data_v41 import training_rows as first
        from vm_authentic_continuation_op_data_v46 import training_rows as second
        old=first(source=source)+second(source=source)
        ids={r["id"] for r in old}; texts={r["text"] for r in old}
        raw=[r for r in raw if r["id"] not in ids and r["text"] not in texts]
    records=[]
    for r in raw:
        side=r["accumulator_side"]
        if side not in ("left","right"):
            raise ValueError("unknown verified operand orientation")
        records.append(dict(id=r["id"],prompt=r["text"],prefix_value=r["verified_intermediate"],
                            final_number_index=r["operand_pointer"],
                            operation={"+":"add","-":"sub","*":"mul"}[r["operator"]],
                            prefix_is_left=side=="left",expected=r["verified_final"],
                            depth=r["source_trace_depth"]))
    return records,corpus


def fit(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    t0,w0=process_time(),perf_counter()
    raw,corpus=training_records(a.source,disjoint_prior_train=a.disjoint_prior_train)
    if len(raw)<24 or len({r["id"] for r in raw})!=len(raw):
        raise ValueError("insufficient or duplicated official TRAIN examples")
    checked=[_row(r,supervised=True) for r in raw]
    if set(r[3][1] for r in checked)!=set(range(len(OPS))):
        raise ValueError("TRAIN cohort lacks an operation class")
    def draw(step):
        return np.random.default_rng(np.random.SeedSequence([552111,a.seed,step])).integers(0,len(raw),BATCH)
    h=sha256()
    for j in range(1,a.steps+1):
        h.update(draw(j).astype("<i8",copy=False).tobytes())
    torch.manual_seed(a.seed)
    model=Model()
    coverage=dict(rows=len(raw),depth_hist=dict(Counter(str(r["depth"]) for r in raw)),
                  operation_hist=dict(Counter(r["operation"] for r in raw)),
                  known_prefix_left=sum(r["prefix_is_left"] for r in raw),
                  known_prefix_right=sum(not r["prefix_is_left"] for r in raw),
                  physical_alternative_occurrences=sum(len(r[1])-1 for r in checked))
    cfg=dict(schema=SCHEMA,arm=a.arm,seed=a.seed,steps=a.steps,threads=a.threads,batch_size=BATCH,
             lr=.003,weight_decay=.01,oracle_prefix_diagnostic=True,
             split="official TRAIN only; never load held in fitting or selection",coverage=coverage,
             disjoint_prior_train=a.disjoint_prior_train,
             source_sha256=_sha(a.source.read_bytes()),data_sha256=_sha(_json(raw)),
             common_input_sha256=_sha(_json([r[:3] for r in checked])),
             target_sha256=_sha(_json([r[3] for r in checked])),order_sha256=h.hexdigest(),
             generator_sha256=_sha(Path(corpus.__file__).read_bytes()),
             code_sha256=_sha(Path(__file__).read_bytes()),
             initial_sha256=_sha(b"".join(t.detach().numpy().tobytes() for t in model.state_dict().values())),
             parameters=sum(t.numel() for t in model.parameters()))
    opt=torch.optim.AdamW(model.parameters(),lr=cfg["lr"],weight_decay=cfg["weight_decay"])
    a.out.mkdir(parents=True,exist_ok=True)
    checkpoint=a.out/"resume.pt"
    if a.resume:
        packet=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if packet["contract"]!=cfg or not 0<packet["step"]<=a.steps:
            raise ValueError("changed final action TRAIN contract")
        model.load_state_dict(packet["model"])
        opt.load_state_dict(packet["optimizer"])
        torch.set_rng_state(packet["rng"])
        start,history=packet["step"],packet["history"]
        expected_resume=list(range(100,start+1,100))
        if start==a.steps and start not in expected_resume:
            expected_resume.append(start)
        if [r["step"] for r in history]!=expected_resume:
            raise ValueError("native checkpoint history is incomplete")
    else:
        if checkpoint.exists():
            raise FileExistsError(checkpoint)
        start,history=0,[]
    tc,tw=t0,w0
    prior_cpu=sum(r["cpu"] for r in history)
    prior_wall=sum(r["wall"] for r in history)
    for step in range(start+1,a.steps+1):
        x,y=collate([raw[i] for i in draw(step)],arm=a.arm,supervised=True)
        loss,counts=action_loss(model(**x),y,x["num_mask"])
        if not torch.isfinite(loss):
            raise ValueError("nonfinite final action loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            nc,nw=process_time(),perf_counter()
            history.append(dict(step=step,loss=float(loss.detach()),cpu=nc-tc,wall=nw-tw,**counts))
            save(checkpoint,dict(step=step,contract=cfg,history=history,model=model.state_dict(),
                                 optimizer=opt.state_dict(),rng=torch.get_rng_state()))
            print(json.dumps(history[-1],allow_nan=False),flush=True)
            tc,tw=nc,nw
    expected=sorted(set(range(100,a.steps+1,100))|{a.steps})
    if [r["step"] for r in history]!=expected or not checkpoint.is_file():
        raise RuntimeError("native checkpoint schedule incomplete")
    weights=a.out/"weights.npz"; temporary=weights.with_suffix(".tmp")
    with temporary.open("wb") as f:
        np.savez_compressed(f,metadata=np.asarray(json.dumps(cfg,sort_keys=True)),
                            **{k:v.detach().numpy() for k,v in model.state_dict().items()})
    temporary.replace(weights)
    result=dict(config=cfg,results=coverage,steps=a.steps,starting_step=start,history=history,
                cpu_seconds=prior_cpu+process_time()-t0,wall_seconds=prior_wall+perf_counter()-w0,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                weights_bytes=weights.stat().st_size,weights_sha256=_sha(weights.read_bytes()),
                native_bytes=checkpoint.stat().st_size,native_sha256=_sha(checkpoint.read_bytes()))
    temp=a.out/"result.tmp"; temp.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    temp.replace(a.out/"result.json")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=650)
    p.add_argument("--threads",type=int,choices=(1,2),default=1)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--disjoint-prior-train",action="store_true")
    a=p.parse_args()
    if not 1<=a.steps<=650:
        p.error("bounded final-action diagnostic")
    print(json.dumps(fit(a),indent=2,allow_nan=False))
