"""Two matched seeds: learn attached cue and negation as separate factors."""
import argparse,math,re,json
from pathlib import Path
from collections import Counter
from random import Random
from hashlib import sha256
from time import time
import torch
from torch import nn
from torch.nn import functional as F
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic

TRAIN=[
 ('{name} must stay [cue] {amount} units. {other} must stay [decoy] {n} units.',False),
 ('{other} must be [decoy] {n} units; {name} must not be [cue] {amount} units.',True),
 ('Set {name} [cue] {amount} and then set {other} [decoy] {n}.',False),
 ('Do not set {name} [cue] {amount}; set {other} [decoy] {n}.',True),
 ('{name} (the unrelated {other} is [decoy] {n}) should be [cue] {amount} units.',False),
 ('{name}, unlike {other} being [decoy] {n}, is not allowed [cue] {amount} units.',True),
 ('Put [decoy] {n} units on {other}. Put [cue] {amount} units on {name}.',False),
 ('Putting [decoy] {n} units on {other} is fine; we forbid putting [cue] {amount} on {name}.',True),
]
DEV=[
 ('A requirement for {name} is [cue] {amount}. A separate requirement for {other} is [decoy] {n}.',False),
 ('A requirement for {name} is to avoid being [cue] {amount}; note that {other} is [decoy] {n}.',True),
 ('We cannot allow {name} to be [cue] {amount} even if {other} remains [decoy] {n}.',True),
 ('Unlike the [decoy] {n} requirement for {other}, {name} needs to be [cue] {amount}.',False),
]
TEST=[
 ('[decoy] {n} applies to {other}; forbid {name} from being [cue] {amount}.',True),
 ('[decoy] {n} applies to {other}; require {name} to be [cue] {amount}.',False),
 ('We reject every {name} count that is [cue] {amount}, even with {other} [decoy] {n}.',True),
 ('We accept only {name} counts that are [cue] {amount}, even with {other} [decoy] {n}.',False),
 ('No {name} amount [cue] {amount} is permitted; {other} still lies [decoy] {n}.',True),
 ('Any {name} amount must lie [cue] {amount}; {other} still lies [decoy] {n}.',False),
 ('When ordering {name}, [cue] {amount} is not allowed; the {other} count is [decoy] {n}.',True),
 ('When ordering {name}, [cue] {amount} is mandatory; the {other} count is [decoy] {n}.',False),
]
NOUNS=['tubes','stands','tools','coins','pens','pins','rails','cards','tags','shelves','switches','mats','spoons','sinks','bags','pots','tanks','bottles','racks','chairs','crates','spacers','fittings','brackets']
W=['above','below','greater than','less than','over','under']
def words(s): return [re.sub(r'^\d[\d.,]*$','<num>',t[0].casefold()) for t in lex(s)]
def synth(spec,owner,names,quantity,number):
    rng=Random(owner)
    ret=[]
    for j in range(number):
        name,other=rng.sample(names,2);amount,num=rng.sample(list(quantity),2)
        # All classes and outside-range numbers are independent of entity names.
        for ix,(form,rev) in enumerate(spec):
            for base in (0,1):  # above threshold (lower), below threshold (upper)
                cue=rng.choice(W[base::2]); dec=rng.choice(W[(1-base)::2])
                sea=form.format(name=name,other=other,amount=amount,n=num).replace('[decoy]',dec)
                cp=len(lex(sea.split('[cue]')[0]))
                text=sea.replace('[cue]',cue)
                nums=lex(text)
                limit=next(i for i,w in enumerate(nums) if w[0]==str(amount))
                toks=words(text)
                y=int((base==0) != rev)
                ret.append((f'{j}_{ix//2}',toks,limit,y,cp,int(base==0),int(rev)))
    return ret

class Net(nn.Module):
    def __init__(self,nt):
        super().__init__();d=40;self.emb=nn.Embedding(nt,d,padding_idx=0)
        self.conv1=nn.Conv1d(d,d,5,padding=2);self.conv2=nn.Conv1d(d,d,7,padding=3)
        self.att=nn.Sequential(nn.Linear(d*3+1,d),nn.Tanh(),nn.Linear(d,1))
        self.base=nn.Linear(d,1);self.rev=nn.Linear(d*3,1)
    def forward(self,t,k):
        e=self.emb(t);z=torch.tanh(self.conv1(e.transpose(1,2)).transpose(1,2)+e)
        z=torch.tanh(self.conv2(z.transpose(1,2)).transpose(1,2)+z)
        q=z[torch.arange(len(k)),k];qg=q[:,None,:].expand_as(z)
        mask=t!=0
        gr=(z*mask[:,:,None]).sum(1)/(mask.sum(1,keepdim=True))
        rel=((torch.arange(t.shape[1])[None,:]-k[:,None])/20).clamp(-4,4).unsqueeze(-1)
        logits=self.att(torch.cat([z,qg,z*qg,rel],-1)).squeeze(-1).masked_fill(~mask,-1e4)
        b=self.base(z).squeeze(-1)
        r=self.rev(torch.cat([z,qg,gr[:,None,:].expand_as(z)],-1)).squeeze(-1)
        signed=(2*b.sigmoid()-1)*(1-2*r.sigmoid())
        prob=(1+(logits.softmax(-1)*signed).sum(1))*.5
        return prob.clamp(1e-6,1-1e-6),logits,b,r

def batch(rows,v):
    length=max(len(r[1]) for r in rows)
    t=torch.tensor([[v.get(w,1) for w in row[1]]+[0]*(length-len(row[1])) for row in rows])
    k,y,c,b,r=zip(*(row[2:] for row in rows))
    return t,torch.tensor(k),torch.tensor(y).float(),torch.tensor(c),torch.tensor(b).float(),torch.tensor(r).float()

def score(model,rows,v):
    model.eval();all_correct={};ok=n=cb=cr=tagged=0
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            group=rows[i:i+32];T,K,Y,C,B,R=batch(group,v);P,L,Q,S=model(T,K)
            hit=((P>=.5)==Y.bool())
            for (rid,*_),h in zip(group,hit.tolist()):all_correct[rid]=all_correct.get(rid,True) and h
            n+=len(group);ok+=int(hit.sum())
            m=R>=0; idx=torch.arange(len(group))[m]; ci=C[m]
            cb+=int(((Q[idx,ci]>=0)==B[m].bool()).sum())
            cr+=int(((S[idx,ci]>=0)==R[m].bool()).sum());tagged+=int(m.sum())
    return dict(n=n,correct=ok,all_groups_correct=sum(all_correct.values()),groups=len(all_correct),diagnostic_cues=tagged,
                oracle_cue_base_ok=cb,oracle_cue_reversal_ok=cr)

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--train',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,required=True);p.add_argument('--threads',type=int,required=True);args=p.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(args.seed)
    s,data=build(args.train);assert s['admitted']
    raw={name:[(doc,t,k,y,st,-1,-1) for doc,t,cs in rr for k,y,st,en,ph,kind in cs] for name,rr in data.items()}
    synthetic=synth(TRAIN,241,NOUNS[:10],range(5,100),48)
    dev=synth(DEV,134,NOUNS[10:16],range(101,220),16)
    test=synth(TEST,191,NOUNS[16:],range(231,580),32)
    assert set(r[1][0] for r in synthetic) and not {tuple(r[1]) for r in synthetic}&{tuple(r[1]) for r in test}
    count=Counter(w for r in raw['train']+synthetic for w in r[1])
    v={w:i+2 for i,w in enumerate(sorted(w for w,n in count.items() if n>=2))}
    plain=Net(len(v)+2);typed=Net(len(v)+2);typed.load_state_dict(plain.state_dict())
    rng=Random(args.seed)
    opt={key:torch.optim.AdamW(net.parameters(),lr=.0015) for key,net in [('plain',plain),('typed',typed)]}
    starts=[];clock=time()
    for step in range(args.steps):
        T,K,Y,C,B,R=batch(rng.sample(raw['train'],16)+rng.sample(synthetic,24),v)
        for key,net in [('plain',plain),('typed',typed)]:
            net.train();o=opt[key];o.zero_grad(set_to_none=True);P,L,Q,S=net(T,K)
            loss=F.binary_cross_entropy(P,Y)
            if key=='typed':
                m=R>=0; ix=torch.arange(len(R))[m];j=C[m]
                loss=loss+.20*F.cross_entropy(L,C)+.15*F.binary_cross_entropy_with_logits(Q[ix,j],B[m])+.15*F.binary_cross_entropy_with_logits(S[ix,j],R[m])
            loss.backward();o.step()
        if step+1 in (100,400,800,args.steps):
            starts.append(dict(step=step+1,elapsed_s=time()-clock))
            print(json.dumps(starts[-1]),flush=True)
    results={key:{'author_held':score(net,raw['test'],v),'authored_dev':score(net,dev,v),'authored_test':score(net,test,v)}
        for key,net in [('plain',plain),('typed',typed)]}
    atomic(args.out,dict(route='part_scoped_auxiliary_direction',seed=args.seed,steps=args.steps,train_source_prompts=len(raw['train']),
       train_authored_prompts=len(synthetic),progress=starts,outputs=results,notes='No OptiBench or V477 data in training or model selection. Disjoint authored word-family/templates from new test. Labels are direction only, not strict inequality. Synthetic transfer and original NL4Opt only.'))
if __name__=='__main__':main()
