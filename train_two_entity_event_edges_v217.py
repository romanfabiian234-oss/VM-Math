"""Train-only branch-edge supervision on controlled goal-switch stories."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import permutations
import json
from operator import add,sub,mul
from pathlib import Path
import random
import re
from audit_grounded_dag_v79 import execute_neural
from experiment_queue import atomic

OPS=("add","sub","mul")
FN=(add,sub,mul)
ENTITIES=("amber","birch","cobalt","dune","elm","fern","ivory","jade")
START={
 "fit":["Every tray started with {n} stones.", "At the beginning each tray held {n} stones."],
 "held":["There were initially {n} stones in each tray.", "The initial stock was {n} stones for every tray."],
}
EVENT={
 "fit":(
    ("At the {time} event the {e} tray received {n} more stones.","The {e} tray gained {n} stones at the {time} event."),
    ("At the {time} event the {e} tray lost {n} stones.","The {e} tray gave away {n} stones at the {time} event."),
    ("At the {time} event the current pile in the {e} tray was replicated into {n} equal piles altogether.",
     "The {time} event made {n} copies in total of the current {e} tray pile."),
 ),
 "held":(
    ("They added another {n} stones to the {e} tray during the {time} event.",
     "During the {time} event another {n} stones arrived at the {e} tray."),
    ("They took {n} stones out of the {e} tray during the {time} event.",
     "During the {time} event {n} stones were removed from the {e} tray."),
    ("The pile of the {e} tray was made into {n} equal copies altogether during the {time} event.",
     "During the {time} event the pile in the {e} tray grew to {n} times its current size."),
 ),
}
QUERY={
 "fit":["How many stones are in the {e} tray after all events?","What is the final total in the {e} tray?"],
 "held":["Give the ending number of stones for the {e} tray.","What number of stones does the {e} tray finish with?"],
}
ORD=tuple(permutations(range(5),3))
def generate(split,n,seed,kinds_pool=None):
    rng=random.Random(seed);groups=[];seen=set()
    while len(groups)<n:
        es=rng.sample(ENTITIES,2);one=rng.randint(7,19)
        kinds=[((rng.randrange(3),rng.randrange(3)) if kinds_pool is None else rng.choice(kinds_pool)) for _ in es]
        amounts=rng.sample(range(2,15),4)
        if one in amounts:continue
        va=[(one,*amounts[2*i:2*i+2]) for i in range(2)]
        traces=[]
        for (op1,op2),(a,b,c) in zip(kinds,va):
            x=FN[op1](a,b);y=FN[op2](x,c);traces.append((x,y))
        if min(x for g in traces for x in g)<0 or max(x for g in traces for x in g)>127 or traces[0][-1]==traces[1][-1]:continue
        src=[(rng.choice(START[split]).format(n=one),one)]
        for i,e in enumerate(es):
            for k,op in enumerate(kinds[i]):
                x=va[i][k+1]
                src.append((rng.choice(EVENT[split][op]).format(time=("first","second")[k],e=e,n=x),x))
        order=list(range(5));rng.shuffle(order)
        seq=tuple(src[i][0] for i in order)
        if seq in seen:continue
        seen.add(seq)
        labels=tuple((order.index(1+2*i),order.index(2+2*i)) for i in range(2))
        goals=tuple((rng.choice(QUERY[split]).format(e=e),ORD.index((order.index(0),*labels[i]))*9+kinds[i][0]*3+kinds[i][1],
                     traces[i][-1]) for i,e in enumerate(es))
        groups.append((seq,tuple(src[i][1] for i in order),labels,goals))
    return groups
def decode(x):
    k,op=divmod(x,9);a,b,c=ORD[k];f,g=divmod(op,3)
    return [(OPS[f],("raw",a),("raw",b)),(OPS[g],("step",0),("raw",c))]
def pack(text):
    return tuple(re.findall(r"[a-z]+|#",re.sub(r"\d+","#",text.lower())))

def train(a,source,*,factorize=False):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.manual_seed(a.seed);rng=random.Random(a.seed)
    vocab={w:i+2 for i,w in enumerate(sorted({w for seq,_,_,g in source["fit"] for txt in (*seq,*(z[0] for z in g)) for w in pack(txt)}))}
    ords=torch.tensor(ORD); self_mask=torch.eye(5,dtype=torch.bool)[None,:,:]
    def batch(groups):
        flat=[];labels=[];gold_edge=[]
        for seq,_,edges,goals in groups:
            for q,y,_ in goals:flat.extend(pack(x) for x in (*seq,q));labels.append(y)
            m=torch.zeros((5,5))
            for i,j in edges:m[i,j]=1.
            gold_edge.extend((m,m))
        length=torch.tensor(list(map(len,flat)));n=max(map(len,flat))
        idx=torch.tensor([[vocab.get(w,1) for w in p]+[0]*(n-len(p)) for p in flat])
        return idx,length,torch.tensor(labels),torch.stack(gold_edge)
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.rnn=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.edge=nn.Sequential(nn.Linear(96,32),nn.Tanh(),nn.Linear(32,1))
            self.joint=nn.Sequential(nn.Linear(48*4+1,72),nn.Tanh(),nn.Linear(72,9))
        def forward(self,idx,length):
            packed=nn.utils.rnn.pack_padded_sequence(self.emb(idx),length,batch_first=True,enforce_sorted=False)
            hh=self.rnn(packed)[1]
            emb=torch.cat((hh[0],hh[1]),dim=-1).reshape(-1,6,48)
            x,q=emb[:,:5],emb[:,5]
            u=x[:,:,None,:].expand(-1,-1,5,-1)
            v=x[:,None,:,:].expand(-1,5,-1,-1)
            e=self.edge(torch.cat((u,v),-1)).squeeze(-1)
            links=e[:,ords[:,1],ords[:,2],None]
            pair=self.joint(torch.cat((x[:,ords].flatten(2),q[:,None,:].expand(-1,len(ORD),-1),links),-1))
            if factorize:
                pair=pair.unflatten(-1,(3,3))
                pair=(pair.mean(-1,keepdim=True)+pair.mean(-2,keepdim=True)).flatten(-2)
            return pair.flatten(1),e
    model=Model()
    init=sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    weights=torch.tensor(6.)
    for _ in range(280):
        tok,length,y,gold=batch(rng.sample(source["fit"],12))
        pred,edge=model(tok,length)
        loss=F.cross_entropy(pred,y)
        if a.arm=="edges":
            mask=(~self_mask).expand_as(edge)
            loss=loss+.4*F.binary_cross_entropy_with_logits(edge[mask],gold[mask],pos_weight=weights)
        opt.zero_grad();loss.backward();opt.step()
    model.eval();result={}; ex=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    with torch.inference_mode():
        for split,items in source.items():
            c=Counter()
            for i in range(0,len(items),20):
                cases=items[i:i+20]
                tok,length,_,_=batch(cases)
                est,edges=model(tok,length)
                est=est.argmax(1).tolist()
                for local,(_,nums,ee,goals) in enumerate(cases):
                    p=est[local*2:local*2+2]
                    flags=[[],[]];c["groups"]+=1
                    for j,(_,y,gold) in enumerate(goals):
                        got,_,_=execute_neural(decode(p[j]),nums,ex)
                        ref,_,_=execute_neural(decode(y),nums,ex)
                        flags[0].append(p[j]==y);flags[1].append(got==gold)
                        c["questions"]+=1;c["oracle_answer"]+=ref==gold
                        c["first_action"]+=decode(p[j])[0]==decode(y)[0]
                        c["exact_plan"]+=flags[0][-1];c["exact_answer"]+=flags[1][-1]
                        c["edge_recall_top2"]+=len(set(ee)&{divmod(k,5) for k in edges[local*2+j].masked_fill(self_mask[0],-1e4).flatten().topk(2).indices.tolist()})
                    c["paired_plan"]+=all(flags[0]);c["paired_answer"]+=all(flags[1])
            result[split]=c
    w=a.out.with_suffix(".pt");temp=w.with_suffix(".partial")
    torch.save(dict(model=model.state_dict(),vocabulary=vocab,arm=a.arm,seed=a.seed),temp);temp.replace(w)
    return dict(arm=a.arm,seed=a.seed,results=result,parameters=sum(x.numel() for x in model.parameters()),
                init=init,updates=280,weight_sha=sha256(w.read_bytes()).hexdigest(),digit_sha=DIGIT_SHA)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    p.add_argument("--arm",choices=("base","edges"));p.add_argument("--seed",type=int,choices=(37,83))
    a=p.parse_args()
    source={"fit":generate("fit",400,21731),"held":generate("held",100,21773)}
    stamp={k:sha256(json.dumps(x).encode()).hexdigest() for k,x in source.items()}
    assert not ({x[0] for x in source["fit"]}&{x[0] for x in source["held"]})
    if not a.arm:
        atomic(a.out,dict(admitted=True,groups={k:len(z) for k,z in source.items()},seals=stamp));raise SystemExit
    receipt=__import__("experiment_queue").read(a.out.with_name("v217-two-entity-seal.json"))
    assert receipt["admitted"] and receipt["seals"]==stamp
    atomic(a.out,dict(seals=stamp,**train(a,source)))
