"""Frozen crossed phrasing diagnostic; never adjust weights or role inputs."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
from audit_grounded_dag_v79 import execute_neural
from experiment_queue import atomic,read
from train_two_entity_event_edges_v217 import ORD,generate,pack,decode

def build(vocab):
    import torch
    from torch import nn
    order=torch.tensor(ORD)
    class M(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(len(vocab)+2,24,padding_idx=0)
            self.rnn=nn.GRU(24,24,batch_first=True,bidirectional=True)
            self.edge=nn.Sequential(nn.Linear(96,32),nn.Tanh(),nn.Linear(32,1))
            self.joint=nn.Sequential(nn.Linear(193,72),nn.Tanh(),nn.Linear(72,9))
        def forward(self,idx,length):
            p=nn.utils.rnn.pack_padded_sequence(self.emb(idx),length,batch_first=True,enforce_sorted=False)
            h=self.rnn(p)[1]
            x=torch.cat((h[0],h[1]),-1).reshape(-1,6,48)
            y,q=x[:,:5],x[:,5]
            e=self.edge(torch.cat((y[:,:,None,:].expand(-1,-1,5,-1),
                                  y[:,None,:,:].expand(-1,5,-1,-1)),-1)).squeeze(-1)
            feat=torch.cat((y[:,order].flatten(2),q[:,None,:].expand(-1,len(ORD),-1),
                            e[:,order[:,1],order[:,2],None]),-1)
            return self.joint(feat).flatten(1).argmax(1)
    return M()
def evaluate(a):
    import torch
    from vm_math_neural_demo import DIGIT,DIGIT_SHA
    from vm_neural_grounded_pipeline import load_executor
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    orig={x[0] for x in generate("fit",400,21731)+generate("held",100,21773)}
    new,alt=(generate(k,128,21809) for k in ("fit","held"))
    assert not (orig&{r[0] for r in new+alt})
    assert all((x[1:3],[(y,z) for _,y,z in x[3]])==(b[1:3],[(y,z) for _,y,z in b[3]]) for x,b in zip(new,alt,strict=True))
    held=sha256(json.dumps((new,alt)).encode()).hexdigest()
    root=a.root
    w=root/f"v217-two-entity-{a.arm}-{a.seed}.pt"
    digest=sha256(w.read_bytes()).hexdigest()
    assert digest==read(w.with_suffix(".json"))["weight_sha"]
    c=torch.load(w,weights_only=True,map_location="cpu");assert (c["arm"],c["seed"])==(a.arm,a.seed)
    d=c["vocabulary"]; m=build(d);m.load_state_dict(c["model"],strict=True);m.eval()
    execnet=load_executor(DIGIT,expected_sha256=DIGIT_SHA)
    stats={}
    with torch.inference_mode():
        for kb,panels in (("familiar",new),("shifted",alt)):
            for kq,pp in (("familiar",new),("shifted",alt)):
                res=Counter()
                for start in range(0,len(panels),16):
                    b,q=panels[start:start+16],pp[start:start+16]
                    seq=[pack(t) for x,y in zip(b,q) for goal in y[3] for t in (*x[0],goal[0])]
                    n=max(map(len,seq));unk=sum(w not in d for s in seq for w in s)
                    idx=torch.tensor([[d.get(w,1) for w in t]+[0]*(n-len(t)) for t in seq])
                    guesses=m(idx,torch.tensor(list(map(len,seq)))).tolist()
                    res["unseen_tokens"]+=unk;res["tokens"]+=sum(map(len,seq))
                    for i,(x,y) in enumerate(zip(b,q)):
                        res["groups"]+=1;plans=[];answers=[]
                        for j,(_,yg,gold) in enumerate(y[3]):
                            guess=guesses[2*i+j]
                            path=decode(guess);gold_p=decode(yg)
                            val,_,_=execute_neural(path,x[1],execnet)
                            plans.append(guess==yg);answers.append(val==gold)
                            res["correct_op_pair"]+=tuple(z[0] for z in path)==tuple(z[0] for z in gold_p)
                            res["correct_binding_order"]+=guess//9==yg//9
                        res["plan"]+=sum(plans);res["answer"]+=sum(answers)
                        res["paired_plan"]+=all(plans);res["paired_answer"]+=all(answers)
                stats[kb+"_"+kq]=res
    return dict(scope=held,results=stats,weight_sha=digest,arm=a.arm,seed=a.seed)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,choices=(1,),required=True)
    p.add_argument("--arm",choices=("base","edges"),required=True)
    p.add_argument("--seed",type=int,choices=(37,83),required=True)
    p.add_argument("--root",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();atomic(a.out,evaluate(a))
