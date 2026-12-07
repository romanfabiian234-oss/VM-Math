"""From-scratch GSM8K answer prediction, with optional answer-first explanations."""
import argparse
import ast
from operator import add,sub,mul,truediv
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import resource
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from learned_arithmetic_chain import save

PIN={"train":"17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
     "test":"3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"}
PAD,UNK,Q,A,END,EOT=range(6)
MAX=192
TOKEN=re.compile(r"[a-z]+|[0-9]|[^\w\s]",re.I)
NUMBER=re.compile(r"-?(?:[0-9]+)(?:\.[0-9]+)?(?:/[0-9]+)?")


def read(base,part):
    raw=(base/(part+".jsonl")).read_bytes()
    if len(raw)>8000000 or hashlib.sha256(raw).hexdigest()!=PIN[part]:
        raise ValueError("wrong published source file")
    return [json.loads(x) for x in raw.splitlines()]


def tokens(t):
    return TOKEN.findall(t.lower())


def separate(a):
    work,final=a.rsplit("####",1)
    numeric=final.strip().replace(",","")
    return work,numeric


def vocabulary(train):
    c=Counter(w for row in train for w in tokens(row["question"]+" "+row["answer"]))
    valid=sorted(c,key=lambda w:(-c[w],w))[:2394]
    vocab=["<pad>","<unk>","<question>","<answer>","<endanswer>","<endtrace>",*valid]
    return vocab,{w:i for i,w in enumerate(vocab)}


def verified_arithmetic(work):
    """Only print assessed gold calculation steps; never called for inference."""
    operators={ast.Add:add,ast.Sub:sub,ast.Mult:mul,ast.Div:truediv}
    def value(node,src,depth=0):
        if depth>16:
            raise ValueError("deep reference expression")
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):
            decimal=ast.get_source_segment(src,node)
            if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?",decimal):
                raise ValueError("unexpected literal")
            return Fraction(decimal)
        if isinstance(node,ast.UnaryOp) and type(node.op) in (ast.UAdd,ast.USub):
            return value(node.operand,src,depth+1)*(1 if type(node.op)==ast.UAdd else -1)
        if isinstance(node,ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](value(node.left,src,depth+1),value(node.right,src,depth+1))
        raise ValueError("unexpected calculation operator")
    out=[]
    for step in re.findall(r"<<([^<>]{1,160})>>",work):
        if step.count("=")!=1:
            continue
        loc,answer=step.split("=")
        loc=loc.strip().replace(",","")
        answer=answer.strip().replace(",","")
        if not NUMBER.fullmatch(answer) or not re.fullmatch(r"[0-9.()+*/ -]+",loc):
            continue
        try:
            if value(ast.parse(loc,mode="eval").body,loc)==Fraction(answer):
                out.append(loc+" = "+answer+" ; ")
        except (ValueError,SyntaxError,ZeroDivisionError,TypeError):
            continue
    return "".join(out)


def encode(row,b,kind):
    p=[Q,*[b.get(w,UNK) for w in tokens(row["question"])],A]
    r,a=separate(row["answer"])
    y=[b.get(w,UNK) for w in tokens(a)]+[END]
    if len(p)+len(y)>MAX:
        return None
    if kind=="think":
        raw=[b.get(w,UNK) for w in tokens(verified_arithmetic(r))]
        room=MAX-len(p)-len(y)
        if room:
            y=raw[:room-1]+[EOT]+y
    if kind in ("aux","process"):
        content=verified_arithmetic(r) if kind=="process" else r
        y=y+[b.get(w,UNK) for w in tokens(content)[:MAX-len(p)-len(y)-1]]+[EOT]
        y=y[:MAX-len(p)]
    return p,y


class Block(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.n1=nn.LayerNorm(d)
        self.n2=nn.LayerNorm(d)
        self.qkv=nn.Linear(d,d*3,bias=False)
        self.out=nn.Linear(d,d,bias=False)
        self.ff=nn.Sequential(nn.Linear(d,3*d),nn.GELU(),nn.Linear(3*d,d))

    def forward(self,x):
        b,l,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,l,3,4,d//4).permute(2,0,3,1,4).unbind()
        z=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(z.transpose(1,2).reshape(b,l,d))
        return x+self.ff(self.n2(x))


class Net(nn.Module):
    def __init__(self,n,d):
        super().__init__()
        self.word=nn.Embedding(n,d)
        self.pos=nn.Embedding(MAX,d)
        self.body=nn.Sequential(Block(d),Block(d),nn.LayerNorm(d))
        nn.init.normal_(self.word.weight,std=.035)
        nn.init.normal_(self.pos.weight,std=.02)

    def forward(self,x):
        l=x.shape[1]
        return self.body(self.word(x)+self.pos(torch.arange(l)))


def batch(rows,indices):
    data=[rows[i] for i in indices]
    length=max(len(p)+len(y)-1 for p,y in data)
    x=np.zeros((len(data),length),np.int64)
    y=np.full((len(data),length),-100,np.int64)
    for i,(p,t) in enumerate(data):
        x[i,:len(p)+len(t)-1]=(p+t)[:-1]
        y[i,len(p)-1:len(p)+len(t)-1]=t
    return torch.from_numpy(x),torch.from_numpy(y)


@torch.no_grad()
def score(net,rows,dicti,vocab,*,full=False,outputs=None,arm="answer"):
    net.eval()
    scoring=np.random.default_rng(601977).permutation(len(rows))[:len(rows) if full else 320]
    answer=valid=unfinished=0
    cap=80 if arm=="think" else 16
    for ix in np.array_split(scoring,(len(scoring)+31)//32):
        ps=[[Q,*[dicti.get(t,UNK) for t in tokens(rows[i]["question"])],A] for i in ix]
        z=torch.zeros(len(ps),MAX,dtype=torch.long)
        lengths=torch.tensor([min(len(p),MAX-2) for p in ps])
        finished=torch.tensor([len(p)>MAX-2 for p in ps])
        overly_long=finished.clone()
        done=torch.zeros_like(finished)
        generated=torch.zeros((len(ps),cap),dtype=torch.long)
        for i,p in enumerate(ps):
            z[i,:lengths[i]]=torch.tensor(p[:lengths[i]])
        ri=torch.arange(len(ps))
        for j in range(cap):
            g=net(z[:,:int(lengths.max())])[ri,lengths-1]
            val=F.linear(g,net.word.weight).argmax(-1)
            generated[:,j]=torch.where(finished,PAD,val)
            z[ri,lengths]=torch.where(finished,PAD,val)
            lengths=lengths+(~finished).long()
            done|=(~finished)&(val==END)
            finished|=(val==END)|(lengths>=MAX-1)
            if bool(finished.all()):
                break
        for row,i in enumerate(ix):
            if outputs is not None:
                outputs[int(i)]=None
            if bool(overly_long[row]) or not bool(done[row]):
                unfinished+=1
                continue
            seq=generated[row].tolist()
            stop=seq.index(END)
            if arm=="think" and EOT not in seq[:stop]:
                unfinished+=1
                continue
            start=seq.index(EOT)+1 if arm=="think" else 0
            got="".join(vocab[t] for t in seq[start:stop])
            gold=separate(rows[i]["answer"])[1]
            if not NUMBER.fullmatch(got) or not NUMBER.fullmatch(gold):
                continue
            try:
                g,a=Fraction(got),Fraction(gold)
            except ZeroDivisionError:
                continue
            valid+=1
            answer+=g==a
            if outputs is not None:
                outputs[int(i)]=str(g)
    return dict(n=len(scoring),correct=answer,valid_numeric=valid,unfinished=unfinished,
                indices_sha256=hashlib.sha256(scoring.astype("<i8").tobytes()).hexdigest())


def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed)
    train=read(a.data,"train")
    v,lookup=vocabulary(train)
    rows=[p for r in train if (p:=encode(r,lookup,a.arm))]
    model=Net(len(v),a.width)
    opt=torch.optim.AdamW(model.parameters(),lr=.0015,weight_decay=.03)
    root=a.out
    root.mkdir(parents=True,exist_ok=True)
    contract=dict(arm=a.arm,seed=a.seed,width=a.width,batch=a.batch,version=1)
    history=[]
    start=0
    if a.resume:
        obj=torch.load(root/"resume.pt",weights_only=True,map_location="cpu")
        if obj["contract"]!=contract:
            raise ValueError("resume settings changed")
        start=obj["step"]
        history=obj["history"]
        model.load_state_dict(obj["model"])
        opt.load_state_dict(obj["optimizer"])
    elif (root/"resume.pt").exists():
        raise FileExistsError(root)
    wall,cpu=time.perf_counter(),time.process_time()
    target_tokens=0
    verified_train_rows=sum(bool(verified_arithmetic(separate(r["answer"])[0])) for r in train) if a.arm in ("process","think") else None
    for step in range(start+1,a.steps+1):
        rng=np.random.default_rng(np.random.SeedSequence([201184,a.seed,step]))
        x,y=batch(rows,rng.integers(0,len(rows),a.batch))
        h=model(x)
        idx=y!=-100
        loss=F.cross_entropy(F.linear(h[idx],model.word.weight),y[idx])
        target_tokens+=int(idx.sum())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        if step%100==0 or step==a.steps:
            history.append([step,float(loss.detach())])
            save(root/"resume.pt",dict(step=step,model=model.state_dict(),optimizer=opt.state_dict(),
                                      contract=contract,history=history))
            print(json.dumps({"step":step,"arm":a.arm,"loss":history[-1][1]}),flush=True)
    wt,ct=time.perf_counter()-wall,time.process_time()-cpu
    # Do not open test data before fit is finished. Sampling is fixed.
    evals=score(model,read(a.data,"test"),lookup,v,arm=a.arm)
    val=root/"weights.npz"
    np.savez_compressed(val,**{k:p.detach().numpy() for k,p in model.state_dict().items()},
                        vocab=np.asarray(v),metadata=np.asarray(json.dumps(contract,sort_keys=True)))
    ret=dict(**contract,parameters=sum(x.numel() for x in model.parameters()),train_rows=len(rows),step=a.steps,
             target_tokens_this_run=target_tokens,train_wall_seconds=wt,train_cpu_seconds=ct,
             peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
             data_sha256=PIN,verified_calculation_rows=verified_train_rows,holdout=evals,weights_sha256=hashlib.sha256(val.read_bytes()).hexdigest(),history=history)
    (root/"result.json").write_text(json.dumps(ret,indent=2)+"\n")
    return ret


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--arm",choices=("answer","aux","process","think"),required=True)
    arg.add_argument("--data",type=Path,required=True)
    arg.add_argument("--out",type=Path,required=True)
    arg.add_argument("--steps",type=int,default=2000)
    arg.add_argument("--width",type=int,default=96)
    arg.add_argument("--batch",type=int,default=24)
    arg.add_argument("--seed",type=int,default=37)
    arg.add_argument("--threads",type=int,default=4)
    arg.add_argument("--resume",action="store_true")
    a=arg.parse_args()
    if not 1<=a.steps<=30000 or not 1<=a.threads<=6 or a.width%4 or not 32<=a.width<=256 or not 8<=a.batch<=96:
        arg.error("invalid CPU budget")
    print(json.dumps(run(a),indent=2))
