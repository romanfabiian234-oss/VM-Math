"""VM-Math research extension: implied-quantity and reversed-root planner.

Training uses official GSM8K TRAIN only. No test labels, network calls, runner
state or prior weights. CPU torch 2.8.0, Python 3.12, 2 threads for replay.
This is a small experiment, not a general solver. Every returned plan is an
uncertified language interpretation; only the integer arithmetic is checked.

File dependencies: d12a_portable_fit.py, d12a_runtime.py,
d12s_integer_plan_classes.py, d12s_integer_plan_extended.py. The signed
integer equivalence catalog is used for training/scoring only, not as an
oracle to choose a solution at inference.
"""
from pathlib import Path
import argparse,hashlib,json,re,random,copy,time
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import permutations,product
from fractions import Fraction
import torch
from torch import nn
from torch.nn import functional as F
from d12a_portable_fit import (SHA,raw,auxiliary,CALC,OPS,calc,Planner,vocab,
    tensorize,select,aux_lattice,first_loss,fingerprint)
from d12a_runtime import parse,validate,apply,export
import d12s_integer_plan_extended as ext

ATOMS=(2,3,4,7,12,60)
ARMS=('mean_trace','mean_domain')
SEEDS=(37,83,109,139,173)
INPUTS='1be22e7b62dd17beb3c14a237a38237d6b5c4ef55d3ce174af773619e25b1fc1'

def formulas(target):
    spans=re.findall(r'<<([^<>]+)>>',target)
    end=re.search(r'####\s*(\d+)\s*$',target)
    if not end or not spans or len(spans)!=target.count('<<') or len(spans)!=target.count('>>'):return
    steps=[]
    for s in spans:
        m=CALC.fullmatch(s)
        if not m:return
        i,u,j,k=m.groups();i,j,k=map(int,(i,j,k));u=OPS.index(u)
        if calc(i,u,j)!=k:return
        steps.append((i,u,j,k))
    if steps[-1][-1]==int(end[1]):return steps

def graph(ns,steps):
    # No arithmetic rewrite: unique source or unique prior register. A
    # constant can only occur when not visible and not yet produced.
    env=defaultdict(list);edges=[]
    for j,z in enumerate(ns):env[z].append(('p',j))
    for j,(a,u,b,c) in enumerate(steps):
        refs=[]
        for z in (a,b):
            if len(env[z])>1:return 'conflicting_origin',None
            refs.append(env[z][0] if env[z] else ('k',z))
        edges.append((refs[0],u,refs[1]));env[c].append(('r',j))
    live={len(steps)-1}
    for i in reversed(range(len(steps))):
        if i not in live:continue
        a,_,b=edges[i]
        for tag,j in (a,b):
            if tag=='r':live.add(j)
    if len(live)<len(steps):return 'disconnected_trace',None
    return 'ok',edges

def runplan(ns,plan):
    i,j,k,u,v=plan
    if not len({i,j,k})==3 or max(i,j,k)>=len(ns) or min(i,j,k)<0:raise ValueError('bad role')
    mid=apply(ns[i],u,ns[j])
    if mid is None:return None
    if v==4:return ns[k]-mid
    if v==5:return apply(ns[k],3,mid)
    return apply(mid,v,ns[k])

def parse_extended(text):
    t,ns=parse(text)
    if len(ns)==2:validate(t+('<n>',),ns+(1,))
    else:validate(t,ns)
    return t,ns

def qualify(row):
    try:t,ns=parse_extended(row['question'])
    except ValueError:return 'unsupported_literal',None
    steps=formulas(row['answer'])
    if not steps or len(steps)!=2:return 'not_exactly_two_marked_binary',None
    status,tree=graph(ns,steps)
    if not tree:return status,None
    (a,u,b),(x,v,y)=tree
    if x==y==('r',0):return 'repeated_register',None
    if x==('r',0):c=y
    elif y==('r',0):
        c=x
        if v in (1,3):v=4 if v==1 else 5
    else:return 'not_chain',None
    roles=[a,b,c]
    if len(set(roles))!=3:return 'reused_operand',None
    missing=[z[1] for z in roles if z[0]=='k']
    if len(missing)>1:return 'multiple_nonvisible',None
    hidden=missing[0] if missing else None
    if hidden is not None:
        if hidden not in ATOMS:return 'outside_constant_bank',None
        if len(ns)>5:return 'no_spare_slot',None
        if hidden in ns:return 'ambiguous_visible',None
    def index(pair):
        if pair[0]=='p':return pair[1]
        assert pair==('k',hidden)
        return len(ns)
    i,j,k=map(index,roles)
    if u in (0,2):i,j=sorted((i,j))
    truth=(i,j,k,u,v)
    values=ns+((hidden,) if hidden else ())
    label=steps[-1][-1];assert runplan(values,truth)==label
    return 'ok',(t,truth,ns,label,hidden)

KEYWORDS={
  2:'twice double doubled pair pairs half halves two',
  3:'triple tripled thrice third thirds three',
  4:'quadruple quarter quarters fourth four',
  7:'seven week weeks',
  12:'twelve dozen dozens year years',
  60:'sixty hour hours minute minutes'}

def lexical(t):
    found=[k for k,v in KEYWORDS.items() if set(v.split())&set(t)]
    return found[0] if found else 2

@lru_cache(maxsize=4)
def lattice(n):
    return tuple((*ijk,u,v) for ijk in permutations(range(n),3) for u,v in product(range(4),range(6)))

@lru_cache(maxsize=4)
def table(n):
    p=lattice(n)
    return torch.tensor([[(6*i+j)*4+u,k*6+v] for i,j,k,u,v in p],dtype=torch.long)

def canonical(p):
    i,j,k,u,v=p
    if u in (0,2):i,j=sorted((i,j))
    return i,j,k,u,v

def lattice_targets(rows,fit=False):
    width=max(len(lattice(max(3,len(x[2])))) for x in rows)
    ij=torch.zeros(len(rows),width,2,dtype=torch.long)
    valid=torch.zeros(len(rows),width,dtype=torch.bool);target=torch.zeros_like(valid)
    atom=torch.full((len(rows),),-100,dtype=torch.long)
    for i,row in enumerate(rows):
        n=max(3,len(row[2]));plans=lattice(n)
        ij[i,:len(plans)]=table(n);valid[i,:len(plans)]=True
        if fit:
            _,p,ns,y,z=row
            assert (len(ns)==2)==(z is not None)
            if z is not None:atom[i]=ATOMS.index(z)
            nums=ns if z is None else ns+(z,)
            assert runplan(nums,p)==y and canonical(p)==p
            for j,other in enumerate(plans):
                if canonical(other)==p:
                    assert runplan(nums,other)==y
                    target[i,j]=True
            assert target[i].sum()==1+int(p[3] in (0,2))
    return ij,valid,target,atom

def score(pred,labels,idx):
    first,last,atom_logits=pred
    ij,valid,positive,atoms=(v[idx] for v in labels)
    W=int(valid.sum(1).max())
    i,j=ij[:,:W].unbind(-1)
    z=first[:,:,0].gather(1,i)+last[:,:,0].gather(1,j)
    joint=torch.bmm(first[:,:,1:],last[:,:,1:].transpose(1,2))*(8**-.5)
    z=z+joint.flatten(1).gather(1,36*i+j)
    return z.masked_fill(~valid[:,:W],-torch.inf),positive[:,:W],atom_logits,atoms

@lru_cache(maxsize=4)
def eqs(n):
    classes=defaultdict(list)
    for i,p in enumerate(lattice(n)):classes[ext.key(p)].append(i)
    return classes

def extended_targets(rows):
    ij,valid,strict,atoms=lattice_targets(rows,True)
    universal=torch.zeros_like(strict)
    profile=Counter()
    for i,(_,truth,ns,y,atom) in enumerate(rows):
        values=ns+(atom,) if atom is not None else ns
        n=len(values);ids=eqs(n)[ext.key(truth)]
        universal[i,ids]=True
        plans=[lattice(n)[k] for k in ids]
        for p in plans:
            assert ext.defined(ext.key(p)[1],values) and runplan(values,p)==y
        novel=all(p[4]>=4 for p in plans)
        profile.update(n=1,universal=len(ids),strict=int(strict[i].sum()),more=len(ids)>int(strict[i].sum()),
          reverse=truth[4]>=4,essential_reverse=novel,physical_essential=novel and atom is None,
          implicit=atom is not None,strict_atom=truth[4]>=4 and atom is not None)
    assert not (strict&~universal).any()
    return (ij,valid,universal,atoms),dict(profile)

class Virtual(Planner):
    def __init__(self,n,mode='mean'):
        super().__init__(n)
        self.end=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,6*9))
        self.cue=nn.Sequential(nn.Linear(96,48),nn.GELU(),nn.Linear(48,len(ATOMS)))
        self.virtual=nn.Parameter(torch.zeros(96))
        self.mode=mode
    def forward(self,x,c,q,p,m):
        ids=x.ne(0);B,W=x.shape;real=m.sum(1)
        char=F.embedding_bag(c.reshape(B*W,8),self.part.weight,mode='mean',padding_idx=0).reshape(B,W,-1)
        u=torch.cat([self.word(x),char,q.float().unsqueeze(-1)],dim=2)
        seq=nn.utils.rnn.pack_padded_sequence(u,ids.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        enc,_=self.enc(seq)
        z,_=nn.utils.rnn.pad_packed_sequence(enc,batch_first=True,total_length=W)
        def pool(mask):return (z*mask[...,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]
        doc=pool(ids);goal=pool(q)
        evidence=self.cue(z)
        if self.mode=='cue':
            logits=evidence.masked_fill(~ids[...,None],-torch.inf)
            atom=logits.logsumexp(1)-ids.sum(1).float().log()[:,None]
            weights=logits.logsumexp(2).softmax(-1)
            implied=(weights[...,None]*z).sum(1)
        elif self.mode=='mean':
            atom=(evidence*ids[...,None]).sum(1)/ids.sum(1)[:,None];implied=doc
        else:raise ValueError('unknown mode')
        ctx=z[torch.arange(B)[:,None],p]
        choose=(torch.arange(6)[None,:]==2)&(real==2)[:,None]
        ctx=torch.where(choose.unsqueeze(-1),(implied+self.virtual)[:,None,:],ctx)
        h=self.slot(torch.cat([ctx,goal[:,None].expand(-1,6,-1),doc[:,None].expand(-1,6,-1)],dim=-1))
        a=h[:,:,None,:].expand(-1,-1,6,-1);b=h[:,None,:,:].expand(-1,6,-1,-1)
        first=self.pair(torch.cat([a,b,a-b,a*b],-1)).reshape(B,144,9)
        last=self.end(h).reshape(B,36,9)
        return first,last,atom


    def candidates(self,rows):
        if not 1<=len(rows)<=128:raise ValueError('batch size')
        for t,ns in rows:
            if len(ns)==2:validate(t+('<n>',),ns+(1,))
            else:validate(t,ns)
        return predict_batch(self,self.v,rows)
    def predict(self,text,route='lexical'):
        if route not in ('lexical','neural','prior'):raise ValueError('unknown atom policy')
        try:t,ns=parse_extended(text)
        except ValueError as e:return dict(status='abstain',reason=str(e))
        atom,free,plan=self.candidates([(t,ns)])[0][route]
        numbers=ns if atom is None else ns+(atom,)
        return dict(status='research_candidate',slots=numbers,implicit_atom=atom,
              atom_policy=route if atom is not None else None,free_plan=free,plan=plan,
              checked_integer_answer=runplan(numbers,plan))


@torch.inference_mode()
def predict_batch(net,v,view):
    net.eval()
    # Inputs have no labels; n=2 creates one virtual role, else none.
    blind=[(t,None,ns,None,None) for t,ns in view]
    x=tensorize(blind,v);grid=lattice_targets(blind)
    out=[]
    for start in range(0,len(view),32):
        idx=list(range(start,min(len(view),start+32)))
        z,_,h,_=score(net(*select(x,idx)),grid,idx)
        ranks=torch.argsort(z,dim=-1,descending=True,stable=True).tolist()
        atoms=h.argmax(1).tolist()
        for i,order,atom in zip(idx,ranks,atoms):
            t,ns=view[i];plans=lattice(max(3,len(ns)));record={}
            raw=plans[order[0]]
            for basis,k in (('neural',ATOMS[atom]),('lexical',lexical(t)),('prior',2)):
                value=k if len(ns)==2 else None
                nums=ns+(k,) if value else ns
                hit=next(plans[j] for j in order if j<len(plans) and runplan(nums,plans[j]) is not None)
                record[basis]=(value,raw,hit)
            out.append(record)
    return out

def design_extended(T,A,seed,arms):
    v=vocab(T+A);torch.manual_seed(seed);rng=random.Random(seed)
    proto=Virtual(v,'mean')
    nets=[copy.deepcopy(proto) for _ in arms]
    for n,arm in zip(nets,arms):n.mode=arm.split("_")[0]
    opts=[torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.01) for m in nets]
    x,y=tensorize(T,v),tensorize(A,v)
    orig=lattice_targets(T,True);extended=extended_targets(T)[0];support=aux_lattice(A)
    def step(fixed=None):
        idx=rng.choices(range(len(T)),k=16) if fixed is None else fixed
        sub=rng.choices(range(len(A)),k=16)
        left=select(x,idx);right=select(y,sub)
        losses=[]
        for m,opt,arm in zip(nets,opts,arms):
            truth=extended if arm.endswith("domain") else orig
            opt.zero_grad(set_to_none=True);m.train()
            z,g,h,k=score(m(*left),truth,idx)
            main=(z.logsumexp(-1)-z.masked_fill(~g,-torch.inf).logsumexp(-1)).mean()
            location=F.cross_entropy(h,k,ignore_index=-100,reduction='sum')/k.ne(-100).sum().clamp_min(1)
            aux=first_loss(m(*right)[0],support,sub)
            loss=main+.5*location+.35*aux
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
            losses.append([float(w.detach()) for w in (main,location,aux)])
        return losses
    return v,nets,opts,rng,step

def final(t):
    suffix=t.rsplit('####',1)[-1].strip()
    assert re.fullmatch(r'-?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?',suffix)
    return Fraction(suffix.replace(',',''))

def prepare(train):
    if not __debug__:raise RuntimeError('source checks require assertions')
    if hashlib.sha256(train.read_bytes()).hexdigest()!=SHA['train']:
        raise ValueError('pin mismatch for GSM8K train')
    seen=set();T=[]
    for row in raw(train,'train'):
        _,item=qualify(row)
        if item is None or item[0] in seen:continue
        t=item[0];seen.add(t)
        if int(hashlib.sha256(' '.join(t).encode()).hexdigest(),16)%7 and (item[4] is None or len(item[2])==2):T.append(item)
    A,_=auxiliary(train,seen)
    if (len(T),len(A))!=(597,749) or fingerprint([T,A])!=INPUTS:
        raise ValueError('training gate mismatch')
    return T,A

def train_one(train,seed,arm):
    if seed not in SEEDS or arm not in ARMS:raise ValueError('unregistered run')
    T,A=prepare(train)
    v,models,_,_,step=design_extended(T,A,seed,(arm,))
    for _ in range(540):step()
    return models[0].eval(),v

def benchmark(model,test):
    if not __debug__:raise RuntimeError('source checks require assertions')
    pin='3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'
    data=test.read_bytes()
    if hashlib.sha256(data).hexdigest()!=pin:raise ValueError('test pin mismatch')
    # Forecast before interpreting any reference answers. No label-defined gate.
    prompts=[json.loads(x)['question'] for x in data.splitlines()]
    view=[];indices=[]
    for i,text in enumerate(prompts):
        try:x=parse_extended(text)
        except ValueError:continue
        view.append(x);indices.append(i)
    forecasts=predict_batch(model,model.v,view)
    validation=[final(json.loads(x)['answer']) for x in data.splitlines()]
    result={}
    for name in ('lexical','neural','prior'):
        right=0
        for i,(t,ns),methods in zip(indices,view,forecasts,strict=True):
            atom,_,chosen=methods[name]
            val=runplan(ns+(atom,) if atom is not None else ns,chosen)
            right+=int(val==validation[i])
        result[name]=right
    return dict(total=len(prompts),answered=len(view),abstentions=len(prompts)-len(view),
                numeric_correct=result,warning='Numeric agreement, not proof of correct language interpretation.')

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    build=sub.add_parser('train');build.add_argument('--train',type=Path,required=True)
    build.add_argument('--archive',type=Path,required=True)
    build.add_argument('--seed',type=int,choices=SEEDS,default=37)
    build.add_argument('--arm',choices=ARMS,default='mean_domain')
    for name in ('predict','benchmark'):
        cmd=sub.add_parser(name);cmd.add_argument('archive',type=Path);cmd.add_argument('digest')
        if name=='predict':cmd.add_argument('prompt')
        else:cmd.add_argument('--test',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if a.command=='train':
        if a.archive.exists():raise FileExistsError('choose a new archive path')
        model,v=train_one(a.train,a.seed,a.arm)
        blob=export(model,v,'fp32');digest=hashlib.sha256(blob).hexdigest()
        Virtual.from_archive(blob,digest)
        with a.archive.open('xb') as f:f.write(blob)
        result=dict(sha256=digest,arm=a.arm,seed=a.seed,nbytes=len(blob),train_inputs=INPUTS)
    else:
        model=Virtual.from_archive(a.archive.read_bytes(),a.digest)
        result=benchmark(model,a.test) if a.command=='benchmark' else model.predict(a.prompt)
    print(json.dumps(result,sort_keys=True))
if __name__=='__main__':main()
