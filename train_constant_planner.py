"""Learn when to use a typed constant, with held program families and real controls."""
import argparse
from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learned_arithmetic_chain import save
from learned_gsm_baseline import Q,UNK,tokens,read,vocabulary
from learned_trace_planner import MENTIONS,LIMIT,OPS,WORDS,choice,loss
from neural_trace_corpus import annotation,Unresolved
from audit_neural_constant_coverage import even,sample
from train_factor_planner import Factor,encode_packed

COUNT=12
CORE=MENTIONS+COUNT


def prepare(path,lexical=None,*,include_source_ids=False):
    raw=read(path,"train")
    v,d=vocabulary(raw)
    if lexical:
        from neural_open_lexicon import VOCAB_ADD,CAP,encode
        v=v+list(VOCAB_ADD)
        d={w:i for i,w in enumerate(v)}
        limit=CAP
        def words_of(text):
            return encode(text,d,lexical)
    else:
        limit=WORDS
        def words_of(text):
            return [d.get(w,UNK) for w in tokens(text)]
    values=[Fraction(k) for k,n in sample([r for r in raw if even(r["question"])],True)["missing"] if n>=5][:COUNT]
    if len(values)!=COUNT:
        raise ValueError("expected twelve predeclared choices")
    modes={k:{} for k in ("literal","enhanced","word")}
    labels={k:{} for k in modes}
    for k,r in enumerate(raw):
        question=r["question"]
        words=[Q,*words_of(question)]
        for mode in modes:
            extra=mode=="enhanced"
            implicit=values if extra else ()
            try:
                spans,trace=annotation(question,r["answer"],word_numbers=mode!="literal",constants=implicit)
            except Unresolved:
                continue
            if len(trace)>=LIMIT or len(words)>limit:
                continue
            ii=[1+len(words_of(question[:x])) for x,_ in spans]
            if not ii or max(ii)>=len(words):
                continue
            m=len(ii)
            def lift(s):
                if s<m:
                    return s
                if s<m+len(implicit):
                    return MENTIONS+s-m
                return CORE+s-m-len(implicit)
            steps=[(OPS[x.op],tuple(lift(i) for i in x.left_slots),
                    tuple(lift(i) for i in x.right_slots)) for x in trace]
            structure="/".join(str(op)+str(int(any(s>=CORE for s in a)))+str(int(any(s>=CORE for s in b)))
                               for op,a,b in steps)
            group="held" if sha256(structure.encode()).digest()[0]%5==0 else "train"
            modes[mode][k]=(words,ii,steps)
            labels[mode][k]=group
    # A question with a changed structural annotation is never allowed to
    # migrate from the common held set into either fit arm.
    held={i for name in ("literal","enhanced") for i,k in labels[name].items() if k=="held"}
    ids={}
    output={}
    for name,m in modes.items():
        ids[name]={"train":[i for i in m if i not in held and labels[name][i]!="held"],
                   "held":[i for i in m if i in held]}
        output[name]={partition:[m[i] for i in keys] for partition,keys in ids[name].items()}
    return (v,values,output,ids) if include_source_ids else (v,values,output)


def batch(rows,ids):
    cases=[rows[i] for i in ids]
    m=max(len(z) for z,s,t in cases)
    jmax=1+max(len(a) for _,_,a in cases)
    tok=np.zeros((len(ids),m),np.int64)
    idx=np.zeros((len(ids),MENTIONS),np.int64)
    visible=np.zeros_like(idx,bool)
    ops=np.full((len(ids),jmax),-100,np.int64)
    l=np.zeros((len(ids),jmax,CORE+jmax),bool)
    r=l.copy()
    for i,(text,slots,steps) in enumerate(cases):
        tok[i,:len(text)]=text
        idx[i,:len(slots)]=slots
        visible[i,:len(slots)]=1
        for j,(o,a,b) in enumerate(steps):
            ops[i,j]=o
            l[i,j,list(a)]=1
            r[i,j,list(b)]=1
        ops[i,len(steps)]=4
    return tuple(torch.from_numpy(x) for x in (tok,idx,visible,ops,l,r))


class ConstantFactor(Factor):
    def __init__(self,v,enabled,d=96):
        super().__init__(v,d)
        self.enabled=enabled
        self.constants=nn.Embedding(COUNT,d)
        nn.init.normal_(self.constants.weight,std=.04)

    def encode(self,tok,positions,valid):
        b=torch.arange(len(tok),device=tok.device)[:,None]
        yes=b.expand_as(positions)[valid]
        flags=torch.zeros_like(tok)
        flags[yes,positions[valid]]=1
        states,res=encode_packed(self.enc,self.emb(tok)+flags[:,:,None]*self.anchor,tok)
        return states,res,states[b,positions]

    def forward(self,tok,positions,valid,steps):
        _,res,actual=self.encode(tok,positions,valid)
        return self.decode(res,actual,valid,steps)

    def decode(self,res,actual,valid,steps,mention_bias=None):
        bank=torch.cat((actual,self.constants.weight[None].expand(len(res),-1,-1)),1)
        valid=F.pad(valid,(0,COUNT),value=self.enabled)
        h=self.initial(res)
        outs=[]
        for j in range(steps):
            a=self.op(h)
            o=choice(a)
            hint=self.op_code(o)
            k=self.key(self.before(bank))
            q=(torch.einsum("bd,bkd->bk",self.left(torch.cat((h,hint),-1)),k)/9.8).masked_fill(~valid,-1e4)
            bias=F.pad(mention_bias,(0,COUNT+j)) if mention_bias is not None else None
            if bias is not None:
                q=(q+bias).masked_fill(~valid,-1e4)
            lv=torch.einsum("bk,bkd->bd",choice(q),bank)
            s=(torch.einsum("bd,bkd->bk",self.right(torch.cat((h,hint,lv),-1)),k)/9.8).masked_fill(~valid,-1e4)
            if bias is not None:
                s=(s+bias).masked_fill(~valid,-1e4)
            rv=torch.einsum("bk,bkd->bd",choice(s),bank)
            vec=self.mix(torch.cat((lv,rv,o),-1))
            h=self.update(vec,h)
            bank=torch.cat((bank,vec[:,None]),1)
            valid=F.pad(valid,(0,1),value=True)
            outs.append((a,F.pad(q,(0,steps-j),value=-1e4),F.pad(s,(0,steps-j),value=-1e4)))
        return tuple(torch.stack(x,1) for x in zip(*outs))


@torch.no_grad()
def measure(net,rows):
    c=Counter(tasks=len(rows))
    net.eval()
    for ids in np.array_split(np.arange(len(rows)),(len(rows)+63)//64):
        x,p,mask,o,l,r=batch(rows,ids)
        a,b,d=(z.argmax(-1) for z in net(x,p,mask,o.shape[1]))
        x=(o>=0)&(o<4)
        left=l.gather(-1,b[...,None]).squeeze(-1)
        right=r.gather(-1,d[...,None]).squeeze(-1)
        f=(a==o)&left&right
        c.update(actions=int(x.sum()),correct_actions=int((x&f).sum()),first=int(f[:,0].sum()),
                 exact=int(torch.where(x,f,(a==4)|(o==-100)).all(-1).sum()),
                 chooses_constant=int((x&(((b>=MENTIONS)&(b<CORE))|((d>=MENTIONS)&(d<CORE)))).sum()))
    return c


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    v,constants,panels=prepare(a.data,a.lexical)
    if a.attention:
        from learned_recurrent_attention import AttentiveFactor
        net=AttentiveFactor(len(v),a.arm=="enhanced",a.attention)
    elif a.triplets:
        from learned_operation_triplets import OperationTriplets,triplet_loss
        net=OperationTriplets(len(v),a.arm=="enhanced",fusion=a.triplets=="reconciled",d=a.triplet_width)
    elif a.joint:
        from learned_joint_operands import JointFactor,joint_loss
        net=JointFactor(len(v),a.arm=="enhanced")
    else:
        net=ConstantFactor(len(v),a.arm=="enhanced")
    input_sha=None
    if a.encoder is not None:
        data=a.encoder.read_bytes()
        input_sha=sha256(data).hexdigest()
        with np.load(a.encoder,allow_pickle=False) as e:
            if e["vocab"].tolist()!=v:
                raise ValueError("pretrained encoder has a different lexical vocabulary")
            mapping={k:torch.from_numpy(e[k].copy()) for k in e.files if k.startswith(("enc.","emb."))}
            dest={k for k in net.state_dict() if k.startswith(("enc.","emb."))}
            if set(mapping)!=dest:
                raise ValueError("missing or unknown encoder tensors")
            r=net.load_state_dict(mapping,strict=False)
            if r.unexpected_keys or any(k.startswith(("enc.","emb.")) for k in r.missing_keys):
                raise ValueError("inconsistent pretrained encoder layout")
    opt=torch.optim.AdamW(net.parameters(),lr=.001)
    fit=panels[a.arm]["train"]
    transfer=[]
    transfer_audit=None
    if a.mathqa is not None:
        if a.arm!="enhanced" or not 100<=a.transfer_steps<=a.steps:
            raise ValueError("MathQA curriculum requires enhanced mode and a later GSM stage")
        from neural_mathqa_transfer import corpus
        transfer,transfer_audit=corpus(a.mathqa,a.data,vocab=v,constants=constants)
        if not transfer:
            raise ValueError("no verified source examples")
    root=a.out
    root.mkdir(parents=True,exist_ok=True)
    contract=dict(arm=a.arm,seed=a.seed,batch=a.batch,version=1,constants=[str(x) for x in constants])
    if a.attention:
        contract["attention_passes"]=a.attention
    if a.lexical:
        contract["lexical_mode"]=a.lexical
    if a.joint:
        contract["joint_operands"]=a.joint
    if a.triplets:
        contract.update(joint_operands="triplet",triplets=a.triplets)
        if a.triplet_width!=96:
            contract["triplet_width"]=a.triplet_width
    if input_sha:
        contract["encoder_sha256"]=input_sha
    if transfer_audit:
        contract["mathqa_sha256"]=transfer_audit["archive_sha256"]
        contract["mathqa_updates"]=a.transfer_steps
    step=0
    log=[]
    if a.resume:
        b=torch.load(root/"resume.pt",weights_only=True,map_location="cpu")
        if b["contract"]!=contract or b["step"]>=a.steps:
            raise ValueError("incompatible previous checkpoint")
        net.load_state_dict(b["model"])
        opt.load_state_dict(b["optimizer"])
        step,log=b["step"],b["history"]
    elif (root/"resume.pt").exists():
        raise FileExistsError(root)
    wall,cpu=time.perf_counter(),time.process_time()
    for j in range(step+1,a.steps+1):
        g=np.random.default_rng(np.random.SeedSequence([82237,a.seed,j]))
        active=transfer if transfer and j<=a.transfer_steps else fit
        tok,p,m,o,l,r=batch(active,g.integers(0,len(active),a.batch))
        if a.triplets:
            logits,_,_,cube=net(tok,p,m,o.shape[1],with_cube=True)
            z=triplet_loss(logits,cube,o,l,r)
        elif a.joint:
            logits,_,_,pairs=net(tok,p,m,o.shape[1],with_joint=True)
            z=joint_loss(logits,pairs,o,l,r,commutative=a.joint=="commute")
        else:
            z=loss(*net(tok,p,m,o.shape[1]),o,l,r)
        opt.zero_grad(set_to_none=True)
        z.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if j%100==0 or j==a.steps:
            log.append([j,float(z.detach())])
            save(root/"resume.pt",dict(step=j,model=net.state_dict(),optimizer=opt.state_dict(),
                                      history=log,contract=contract))
            print(json.dumps(dict(arm=a.arm,step=j,loss=log[-1][1])),flush=True)
    t,c=time.perf_counter()-wall,time.process_time()-cpu
    results={f"{mode}_{part}":measure(net,rows if part=="held" else rows[:300])
             for mode,data in panels.items() for part,rows in data.items()}
    artifact=root/"weights.npz"
    np.savez_compressed(artifact,**{k:x.detach().numpy() for k,x in net.state_dict().items()},
                        metadata=np.asarray(json.dumps(contract,sort_keys=True)),vocab=np.asarray(v))
    ret=dict(**contract,steps=a.steps,train_rows=len(fit),panels=results,parameters=sum(x.numel() for x in net.parameters()),
             history=log,transfer_audit=transfer_audit,wall_seconds=t,cpu_seconds=c,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             weights_sha256=sha256(artifact.read_bytes()).hexdigest())
    (root/"result.json").write_text(json.dumps(ret,indent=2)+"\n")
    return ret


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=("literal","enhanced","word"),required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--step",dest="steps",type=int,default=3200)
    p.add_argument("--batch",type=int,default=32)
    p.add_argument("--seed",type=int,default=37)
    p.add_argument("--threads",type=int,default=3)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--mathqa",type=Path)
    p.add_argument("--encoder",type=Path)
    p.add_argument("--attention",type=int,choices=(1,3))
    p.add_argument("--lexical",choices=("masked","spelled"))
    p.add_argument("--joint",choices=("strict","commute"))
    p.add_argument("--triplets",choices=("independent","reconciled"))
    p.add_argument("--triplet-width",type=int,choices=(96,128),default=96)
    p.add_argument("--transfer-steps",type=int,default=1200)
    a=p.parse_args()
    if not 1<=a.steps<=16000 or not 8<=a.batch<=96 or not 1<=a.threads<=6 or (a.attention and a.encoder) or (a.lexical and (a.attention or a.encoder or a.mathqa)) or (a.joint and (a.attention or a.lexical)):
        p.error("invalid local budget or incompatible encoder/data combination")
    if a.triplets and (a.attention or a.lexical or a.joint or a.encoder or a.mathqa or a.arm!="enhanced"):
        p.error("operation triplets use the plain enhanced encoder and official GSM training")
    if a.triplet_width!=96 and a.triplets!="reconciled":
        p.error("width experiment is restricted to reconciled triplets")
    print(json.dumps(run(a),indent=2))
