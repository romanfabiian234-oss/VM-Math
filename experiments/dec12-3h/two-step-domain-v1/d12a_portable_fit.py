"""Rebuild one frozen compact VM-Math two-step model from pinned GSM8K TRAIN.

Use exactly Python 3.12, pytorch 2.8.0+cpu on CPU, two threads, for byte
replay checks. Different machines may round differently. Requires
d12a_runtime.py and d12s_integer_plan_classes.py; no queue, remote calls,
test labels, checkpoints, paid APIs or model downloads.

Source: openai/grade-school-math, commit 3101c7d5072418e28b9008a6636bde82a006892c,
grade_school_math/data/train.jsonl. V416-equivalent primary gate and V441
operator convention from VM-Math. Author arithmetic checks are necessary,
not certification of the natural-language semantics.

FAQ: legal_trace reproduces the within-trial control. raw_domain uses a
number-blind normalizer over all three-distinct-slot programs, including
illegal on today's numeric instance, and all universally interchangeable
integer-defined gold paths. All arms use identical auxiliary updates.
"""
import argparse,collections,copy,hashlib,json,random,re,time,zlib
from pathlib import Path
from functools import lru_cache
from itertools import permutations,product
import torch
from torch import nn
from torch.nn import functional as F
from d12a_runtime import Engine,export,TOKEN,OP as OPS,apply as calc,execute
from d12s_integer_plan_classes import rational_key as expression,key,defined

SHA={'train':'17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'}
INPUTS='3d3ef880db3b7923d25cad41236f8f89856dfbf89166154e455be41b8b327bd4'
ARMS=('legal_trace','legal_domain','raw_trace','raw_domain')
CALC=re.compile(r"\s*(\d+)\s*([+\-*/])\s*(\d+)\s*=\s*(\d+)\s*")

def screen(raw):
    q=raw["question"]; trace=raw["answer"]
    if re.search(r"\d[.,:/-]\d|(?<!\d)-\d",q):return None
    m=[CALC.fullmatch(t) for t in re.findall(r"<<([^<>]+)>>",trace)]
    if len(m)!=2 or not all(m):return None
    a,o,b,c=m[0].groups(); d,p,e,f=m[1].groups()
    a,b,c,d,e,f=map(int,(a,b,c,d,e,f));o,p=OPS.index(o),OPS.index(p)
    if calc(a,o,b)!=c or calc(d,p,e)!=f:return None
    if d==c and e!=c:z=e
    elif e==c and d!=c and p in (0,2):z=d
    else:return None
    end=re.search(r"####\s*(\d+)\s*$",trace)
    if not end or int(end[1])!=f:return None
    tx=TOKEN.findall(q.lower().replace("’","'"))
    ns=[int(t) for t in tx if t.isascii() and t.isdigit()]
    if not 3<=len(ns)<=6 or len(set(ns))!=len(ns) or len({a,b,z})!=3 or not {a,b,z}<=set(ns) or len(tx)>150:return None
    i,j,k=map(ns.index,(a,b,z))
    if o in (0,2):i,j=sorted((i,j))
    mask=tuple("<n>" if t.isascii() and t.isdigit() else t for t in tx)
    return mask,(i,j,k,o,p),tuple(ns),f

def raw(path,split):
    b=Path(path).read_bytes()
    assert hashlib.sha256(b).hexdigest()==SHA[split]
    return [json.loads(l) for l in b.splitlines()]

def mask(q):
    tokens=TOKEN.findall(q.lower().replace('’',"'"))
    return tuple('<n>' if w.isascii() and w.isdigit() else w for w in tokens)

def auxiliary(train,forbidden):
    seen=set(forbidden);reasons=collections.Counter();rows=[]
    for r in raw(train,'train'):
        q=r['question'];target=r['answer'];stem=mask(q)
        if stem in seen:reasons['excluded_stem']+=1;continue
        if len(stem)>150 or not 2<=stem.count('<n>')<=6 or re.search(r'\d[.,:/-]\d|\b[a-zA-Z]+\d|\d[a-zA-Z]+\b|(?<!\d)-\s*\d|\d\s*%',q):
            reasons['unsupported_number']+=1;continue
        if int(hashlib.sha256(' '.join(stem).encode()).hexdigest(),16)%7==0:
            reasons['excluded_by_dev_partition']+=1;continue
        ns=tuple(map(int,re.findall(r'[0-9]+',q)))
        spans=re.findall(r'<<([^<>]+)>>',target)
        if not spans or len(spans)!=target.count('<<') or len(spans)!=target.count('>>'):
            reasons['invalid_span']+=1;continue
        m=CALC.fullmatch(spans[0]);ans=re.search(r'####\s*(\d+)\s*$',target)
        if m is None or not ans:reasons['invalid_first_or_answer']+=1;continue
        a,op,b,c=m.groups();a,b,c=map(int,(a,b,c));op=OPS.index(op)
        if a==b or ns.count(a)!=1 or ns.count(b)!=1:
            reasons['ambiguous_first']+=1;continue
        if calc(a,op,b)!=c:
            reasons['invalid_calc']+=1;continue
        # Audit every marked equation as exact and trace first-step
        # dependence when later operands do not have unique provenance.
        ok=True; ancestors=[]; available=collections.defaultdict(list)
        for x in ns:available[x].append(frozenset())
        for j,t in enumerate(spans):
            h=CALC.fullmatch(t)
            if not h:ok=False;break
            u,o,v,w=h.groups();u,v,w=map(int,(u,v,w))
            if calc(u,OPS.index(o),v)!=w:ok=False;break
            if j:
                # Only require ancestry to be witnessed uniquely for at least one side.
                depends=any(len(available[p])==1 and 0 in available[p][0] for p in (u,v))
            else:depends=True
            available[w].append(frozenset([0]) if depends else frozenset())
        if not ok or w!=int(ans[1]) or not depends:
            reasons['unverified_remainder_or_dependency']+=1;continue
        i,j=ns.index(a),ns.index(b)
        if op in (0,2):i,j=sorted((i,j))
        seen.add(stem)
        rows.append((stem,(i,j,op),ns,len(spans)))
    return rows,dict(reasons)

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,separators=(',',':')).encode()).hexdigest()

def vocab(training):
    return {t:j+2 for j,t in enumerate(sorted({t for r in training for t in r[0]}))}

def wordgrams(w):
    s='^'+w+'$'
    return [1+zlib.crc32(s[j:j+3].encode())%1023 for j in range(min(8,max(1,len(s)-2)))]

def encode(r,v):
    t=r[0];x=[v.get(w,1) for w in t];parts=[wordgrams(w) for w in t]
    start=max((j+1 for j,s in enumerate(t[:-1]) if s in ('.','!','?')),default=0)
    q=[j>=start for j in range(len(t))]
    nums=[j for j,w in enumerate(t) if w=='<n>']
    assert 2<=len(nums)<=6
    return x,parts,q,nums

def tensorize(records,v):
    raw=[encode(r,v) for r in records]
    W=max(len(z[0]) for z in raw)
    x=torch.zeros(len(raw),W,dtype=torch.long);c=torch.zeros(len(raw),W,8,dtype=torch.long)
    q=torch.zeros_like(x,dtype=torch.bool); p=torch.zeros((len(raw),6),dtype=torch.long)
    m=torch.zeros_like(p,dtype=torch.bool)
    for i,(words,parts,query,nums) in enumerate(raw):
        l=len(words)
        x[i,:l]=torch.tensor(words);q[i,:l]=torch.tensor(query)
        p[i,:len(nums)]=torch.tensor(nums);m[i,:len(nums)]=True
        c[i,:l]=torch.tensor([g+[0]*(8-len(g)) for g in parts])
    return x,c,q,p,m

def select(batch,idx):
    x,c,q,p,m=(r[idx] for r in batch)
    length=int((x>0).sum(1).max())
    return x[:,:length],c[:,:length],q[:,:length],p,m

class Planner(Engine):
    def forward(self,x,c,q,p,m):
        ids=x.ne(0);B,W=x.shape
        char=F.embedding_bag(c.reshape(B*W,8),self.part.weight,mode='mean',padding_idx=0).reshape(B,W,-1)
        u=torch.cat([self.word(x),char,q.float().unsqueeze(-1)],dim=2)
        seq=nn.utils.rnn.pack_padded_sequence(u,ids.sum(1).cpu(),batch_first=True,enforce_sorted=False)
        enc,_=self.enc(seq)
        z,_=nn.utils.rnn.pad_packed_sequence(enc,batch_first=True,total_length=W)
        def pool(mask):return (z*mask[...,None]).sum(1)/mask.sum(1).clamp_min(1)[:,None]
        doc=pool(ids);goal=pool(q)
        ctx=z[torch.arange(B)[:,None],p]
        h=self.slot(torch.cat([ctx,goal[:,None].expand(-1,6,-1),doc[:,None].expand(-1,6,-1)],dim=-1))
        a=h[:,:,None,:].expand(-1,-1,6,-1)
        b=h[:,None,:,:].expand(-1,6,-1,-1)
        first=self.pair(torch.cat([a,b,a-b,a*b],-1)).reshape(B,144,9)
        last=self.end(h).view(B,24,9)
        return first,last

def actions(ground):
    a,b,o=ground
    pair=(6*a+b)*4+o
    return [pair,(6*b+a)*4+o] if o in (0,2) else [pair]

def aux_lattice(records):
    slots=torch.arange(6)
    n=torch.tensor([len(r[2]) for r in records])
    valid=slots[None,:]<n[:,None]
    pair=valid[:,:,None]&valid[:,None,:]&(~torch.eye(6,dtype=torch.bool))[None,:,:]
    mask=pair[:,:,:,None].expand(-1,-1,-1,4).reshape(len(n),-1)
    gold=torch.zeros_like(mask)
    for i,r in enumerate(records):
        gt=r[1]
        a,b,u=gt if len(gt)==3 else (gt[0],gt[1],gt[3])
        gold[i,actions((a,b,u))]=True
    assert (mask|~gold).all()
    return mask,gold

def first_loss(first,aux,idx):
    a,b=aux
    z=first[:,:,0]
    return (z.masked_fill(~a[idx],-torch.inf).logsumexp(-1)-z.masked_fill(~b[idx],-torch.inf).logsumexp(-1)).mean()

@lru_cache(maxsize=8)
def lattice(n):
    return tuple((a,b,c,o,v) for a,b,c in permutations(range(n),3) for o,v in product(range(4),repeat=2))

def compile_targets(data,supervise=True):
    N=max(len(x[2]) for x in data);W=len(lattice(N))
    first=torch.zeros((len(data),W),dtype=torch.long);last=torch.zeros_like(first)
    valid=torch.zeros_like(first,dtype=torch.bool);check=torch.zeros_like(valid)
    gold=torch.zeros_like(valid)
    for i,record in enumerate(data):
        ns=record[2];rows=lattice(len(ns))
        first[i,:len(rows)]=torch.tensor([(a*6+b)*4+o for a,b,c,o,v in rows])
        last[i,:len(rows)]=torch.tensor([4*c+v for a,b,c,o,v in rows])
        valid[i,:len(rows)]=True
        vals=[execute(ns,y) for y in rows]
        check[i,:len(rows)]=torch.tensor([x is not None for x in vals])
        if supervise:
            y=record[1];target=record[3]
            allowed=actions((y[0],y[1],y[3]))
            hit=(first[i,:,None]==torch.tensor(allowed)).any(1)&(last[i]==4*y[2]+y[4])&valid[i]
            gold[i]=hit
            assert int(hit.sum())==len(allowed) and (check[i]|~hit).all()
            assert all(vals[j]==target for j in hit.nonzero().flatten().tolist())
    return first,last,valid,check,gold

def score(pred,target,idx,check=True,links=True):
    a,b=pred;ia,ib,ok,legal,gold=(v[idx] for v in target)
    # truncate padding based on candidate counts only, independent of labels
    L=int(ok.sum(1).max())
    ia,ib=ia[:,:L],ib[:,:L]
    z=a[:,:,0].gather(1,ia)+b[:,:,0].gather(1,ib)
    if links:
        affinity=torch.bmm(a[:,:,1:],b[:,:,1:].transpose(1,2))*(8**-.5)
        z=z+affinity.reshape(len(idx),-1).gather(1,ia*24+ib)
    return z.masked_fill(~(legal if check else ok)[:,:L],-torch.inf),gold[:,:L]

@lru_cache(maxsize=4)
def domain_classes(n):
    exact={};rational={};ei=[];ri=[]
    for p in lattice(n):
        z=key(p);s=expression(p);assert z[0]==s
        ei.append(exact.setdefault(z,len(exact)))
        ri.append(rational.setdefault(s,len(rational)))
    assert len(exact)==56*__import__('math').comb(n,3)
    return torch.tensor(ei),torch.tensor(ri),exact,rational

def targets(data):
    base=compile_targets(data,True)
    first,last,valid,legal,recorded=base
    whole=torch.zeros_like(recorded);rational=torch.zeros_like(recorded)
    for i,r in enumerate(data):
        n=len(r[2]);eq,rq,ep,rp=domain_classes(n)
        z=key(r[1])
        whole[i,:len(eq)]=eq.eq(ep[z])
        rational[i,:len(rq)]=rq.eq(rp[z[0]])
        assert defined(z[1],r[2])
    assert not (recorded & ~whole).any()
    assert not (whole & ~legal).any()
    assert not (whole & ~rational).any()
    return base,(*base[:4],whole),rational

def design(T,A,seed,arms=ARMS):
    torch.manual_seed(seed);rng=random.Random(seed)
    v=vocab(T+A);net=Planner(v)
    models=[copy.deepcopy(net) for _ in arms]
    opts=[torch.optim.AdamW(m.parameters(),lr=.0017,weight_decay=.01) for m in models]
    trace,dom,_=targets(T)
    primary=tensorize(T,v);support=tensorize(A,v);partial=aux_lattice(A)
    def step():
        idx=rng.choices(range(len(T)),k=16);alt=rng.choices(range(len(A)),k=16)
        xt=select(primary,idx);xa=select(support,alt)
        losses=[]
        for name,m,o in zip(arms,models,opts,strict=True):
            m.train();o.zero_grad(set_to_none=True)
            z,pos=score(m(*xt),dom if name.endswith('domain') else trace,idx,check=name.startswith('legal'))
            ce=(z.logsumexp(-1)-z.masked_fill(~pos,-torch.inf).logsumexp(-1)).mean()
            side=first_loss(m(*xa)[0],partial,alt)
            loss=ce+.35*side
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);o.step()
            losses.append([float(ce.detach()),float(side.detach())])
        return losses
    return v,models,opts,rng,step

def sources(train):
    if not __debug__:raise RuntimeError('assertions required')
    if hashlib.sha256(train.read_bytes()).hexdigest()!=SHA['train']:
        raise ValueError('wrong GSM8K TRAIN revision')
    T=[];seen=set()
    for row in raw(train,'train'):
        r=screen(row)
        if not r or r[0] in seen:continue
        seen.add(r[0])
        if int(hashlib.sha256(' '.join(r[0]).encode()).hexdigest(),16)%7:T.append(r)
    A,_=auxiliary(train,seen)
    if (len(T),len(A))!=(312,935) or fingerprint([T,A])!=INPUTS:
        raise ValueError('wrong primary or auxiliary screen')
    return T,A

def train_one(path,arm,seed):
    if arm not in ARMS or seed not in (37,83,109,139,173):raise ValueError('unregistered arm or seed')
    T,A=sources(path)
    v,models,_,_,step=design(T,A,seed,(arm,))
    for _ in range(420):step()
    return models[0].eval(),v

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--arm',choices=ARMS,default='raw_domain')
    p.add_argument('--seed',type=int,choices=(37,83,109,139,173),default=37)
    p.add_argument('--codec',choices=('fp32','fp16'),default='fp32')
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(1)
    if a.archive.exists():raise FileExistsError('choose a new archive path')
    model,v=train_one(a.train,a.arm,a.seed)
    blob=export(model,v,a.codec);digest=hashlib.sha256(blob).hexdigest()
    test=Engine.from_archive(blob,digest)
    with a.archive.open('xb') as f:f.write(blob)
    print(json.dumps(dict(bytes=len(blob),sha256=digest,arm=a.arm,seed=a.seed,input_sha256=INPUTS)))
if __name__=='__main__':main()
