"""Offline paired weak-label UMWP category 2 diagnostic with author-root split."""
import argparse,collections,hashlib,json,math,random,re,time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from research_umwp_answerability_v446 import SHA,words,positions
from research_umwp_author_witness_v448 import data
from research_gsm_role_margin_v416 import atomic_json,journal

def mask(t):
    return tuple('<n>' if token[0].isdigit() else token for token in t)

def select(src,admit,controls):
    pairs_by_src=collections.defaultdict(list)
    excluded={r['id'] for r in admit['pairs']}|{r['parent_id'] for r in admit['pairs']}
    excluded|={r['id'] for r in controls['reviewed_exact_controls']}
    excluded.add(controls['baseline']['deferred_author_label']['id'])
    for r in src.values():
        if r['answerable'] or r['category']!=2 or r['answer'] is not None:continue
        if len(r['relevant_ids'])!=1:continue
        pid=r['relevant_ids'][0]; p=src[pid]
        if pid in excluded or r['id'] in excluded or not p['answerable'] or p['source']!=r['source']:continue
        q=[words(x['question']) for x in (p,r)]
        if any(not k or k[-1]!='?' or len(k)>170 for k in q):continue
        tokens=tuple(mask(k) for k in q)
        if tokens[0]==tokens[1]:continue
        if len(set(tokens))!=2:continue
        pairs_by_src[r['source']].append((pid,tokens,tuple(bool(list(positions(k))) for k in q)))
    seen=set()
    assigned={}; rejects=collections.Counter()
    for s in ('GSM8K','SVAMP','MultiArith','ASDiv'):
        assigned[s]=[]
        for pid,t,c in sorted(pairs_by_src[s],key=lambda a:a[0]):
            def key(txt):return tuple(w for w in txt if w not in {'.',',','!','?'})
            keys=set(map(key,t))
            if len(keys)!=2 or keys&seen:rejects[s]+=1;continue
            seen.update(keys);assigned[s].append((pid,t,c))
    source=assigned.pop('GSM8K')
    rank=lambda r:int(hashlib.sha256(('v452:'+' '.join(r[1][0])).encode()).hexdigest(),16)%5
    train=[r for r in source if rank(r)!=0]; dev=[r for r in source if rank(r)==0]
    if len(train)<300 or len(dev)<70 or min(map(len,assigned.values()))<30:raise ValueError('source thresholds were not met')
    return train,dev,assigned,dict(rejects)

def split(ts):
    last=[i+1 for i,t in enumerate(ts[:-1]) if t in ('.','!','?') and len(ts)-i>=5]
    return last[-1] if last else max(1,len(ts)-min(8,len(ts)//2))

def content(ts):
    cut=split(ts)
    keep=lambda t:t not in {'.',',','!','?',':',';','"',"'","-"}
    clean=tuple(x for x in ts if keep(x))
    edge=sum(keep(x) for x in ts[:cut])
    return clean,max(1,min(len(clean)-1,edge))
def make(train,dev,ext):
    v={w:i+2 for i,w in enumerate(sorted({w for _,ts,_ in train for t in ts for w in content(t)[0]}))}
    cut=[content(t)[1]/len(content(t)[0]) for _,ts,_ in train for t in ts];sham=sorted(cut)[len(cut)//2]
    def one(rs):
        ids=[]; cuts=[]; y=[]
        for _,ts,_ in rs:
            for k,raw in enumerate(ts):
                t,edge=content(raw)
                ids.append(torch.tensor([v.get(w,1) for w in t],dtype=torch.long))
                cuts.append((edge,max(1,min(len(t)-1,int(sham*len(t))))))
                y.append(float(k))
        return nn.utils.rnn.pad_sequence(ids,batch_first=True),torch.tensor(cuts),torch.tensor(y)
    return len(v)+2,one(train),one(dev),{k:one(r) for k,r in ext.items()}

class Net(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.emb=nn.Embedding(n,36,padding_idx=0);self.conv=nn.Conv1d(36,48,3,padding=1)
        self.gate=nn.Linear(48,48,bias=False);self.head=nn.Sequential(nn.Linear(144,48),nn.GELU(),nn.Linear(48,1))
    def forward(self,x,s):
        pos=torch.arange(x.shape[1])[None,:]
        both=x.ne(0)
        body=both & (pos<s[:,None]);q=both & ~body
        h=F.gelu(self.conv(self.emb(x).transpose(1,2))).transpose(1,2)
        def avg(m):return (h*m[:,:,None]).sum(1)/m.sum(1).clamp_min(1)[:,None]
        v=avg(q); u=avg(body)
        att=(self.gate(v)[:,None,:]*h).sum(-1)/(48**.5)
        w=att.masked_fill(~body,-1e4).softmax(1)
        ctx=(h*w[:,:,None]).sum(1)
        return self.head(torch.cat((v,u,ctx),dim=1)).squeeze(1)

def summarize(logits,raw,cut):
    rows=logits.reshape(-1,2); c=collections.Counter()
    assert len(rows)==len(raw)
    for (v0,v1),(_,ts,cues) in zip(rows.tolist(),raw):
        same=cues[0]==cues[1]
        ok=(v0<cut<=v1)
        c['pairs']+=1;c['both_correct']+=ok;c['ordering_correct']+=v1>v0
        same_len=len(content(ts[0])[0])==len(content(ts[1])[0])
        for k,value in [('same_cue',same),('same_length',same_len),('same_cue_and_length',same and same_len)]:
            if value:c[k+'_n']+=1;c[k+'_correct']+=ok;c[k+'_ordering_correct']+=v1>v0
    assert c['both_correct']<=c['pairs'] and c['ordering_correct']<=c['pairs']
    assert all(c[k+'_correct']<=c[k+'_n'] for k in ('same_cue','same_length','same_cue_and_length'))
    return dict(c)
def choice(logits,raw):
    p=(-1.,-.5,-.25,0.,.25,.5,1.)
    return max(p,key=lambda t:(summarize(logits,raw,t)['both_correct'],-abs(t),-t))
def infer(n,A,j):
    n.eval()
    with torch.inference_mode():return torch.cat([n(x,c[:,j]) for x,c in zip(A[0].split(64),A[1].split(64))])

def bags(rows,dim):
    m=torch.zeros(len(rows)*2,dim)
    y=torch.arange(len(rows)*2)%2
    for i,(_,ts,_) in enumerate(rows):
        for j,raw in enumerate(ts):
            t,_=content(raw)
            feats=[(w,) for w in t]+list(zip(t,t[1:]))
            for k,n in collections.Counter(feats).items():
                hashed=int(hashlib.blake2b(' '.join(k).encode(),digest_size=8).hexdigest(),16)
                m[i*2+j,hashed%dim]+=(1+math.log(n))*(1 if (hashed>>63)==0 else -1)
    return F.normalize(m,dim=1),y.float()
def bag_baseline(train,dev,ext):
    dim=4096; x,y=bags(train,dim);n=nn.Linear(dim,1)
    nn.init.zeros_(n.weight);nn.init.zeros_(n.bias)
    o=torch.optim.LBFGS(n.parameters(),lr=1.,max_iter=60,line_search_fn='strong_wolfe')
    def f():
        o.zero_grad()
        loss=F.binary_cross_entropy_with_logits(n(x).squeeze(1),y)+.003*n.weight.square().sum()
        loss.backward();return loss
    o.step(f)
    with torch.inference_mode():
        dd=n(bags(dev,dim)[0]).squeeze(1);t=choice(dd,dev)
        return dict(threshold=t,dev=summarize(dd,dev,t),
            external={k:summarize(n(bags(v,dim)[0]).squeeze(1),v,t) for k,v in ext.items()})

def length_baseline(train,dev,ext):
    # Length-only optimal paired threshold on dev; not an inferred semantic cue.
    lengths=lambda rows:torch.tensor([len(content(t)[0]) for _,ts,_ in rows for t in ts],dtype=torch.float)
    L=lengths(train); med=L.median()
    fun=lambda rows,sign:(lengths(rows)-med)*sign
    direction,cut=max(((s,float(k)) for s in (1,-1) for k in range(-30,31)),
        key=lambda ck:summarize(fun(dev,ck[0]),dev,ck[1])['both_correct'])
    return dict(direction=direction,cut=cut,external={k:summarize(fun(v,direction),v,cut) for k,v in ext.items()})
def fit(v,T,D,X,train,dev,ext,seed,steps,progress):
    torch.manual_seed(seed);nets=[Net(v),Net(v)];nets[1].load_state_dict(nets[0].state_dict())
    opt=[torch.optim.AdamW(n.parameters(),lr=.002,weight_decay=.02) for n in nets]
    r=random.Random(seed+4520);best=[None,None]
    start=time.monotonic()
    for i in range(1,steps+1):
        pairs=r.choices(range(len(train)),k=20)
        ix=[j for p in pairs for j in (2*p,2*p+1)]
        x,c,y=(z[ix] for z in T)
        for j,(n,o) in enumerate(zip(nets,opt)):
            n.train();o.zero_grad(set_to_none=True);z=n(x,c[:,j])
            pair=z.view(-1,2);loss=F.binary_cross_entropy_with_logits(z,y)+.25*F.softplus(pair[:,0]-pair[:,1]).mean()
            loss.backward();nn.utils.clip_grad_norm_(n.parameters(),1.);o.step()
            if i%125==0 or i==steps:
                dd=infer(n,D,j);th=choice(dd,dev);s=summarize(dd,dev,th)
                key=(s['both_correct'],s.get('same_cue_correct',0),-i)
                if best[j] is None or key>best[j][0]:
                    best[j]=(key,i,th,s,{k:w.detach().clone() for k,w in n.state_dict().items()})
        if i%250==0 or i==steps:
            journal(progress,'optimizer_progress',seed=seed,step=i,elapsed_s=time.monotonic()-start,
                    dev=[b[-2] for b in best])
    results=[]
    for j,(key,i,th,s,w) in enumerate(best):
        n=nets[j];n.load_state_dict(w)
        results.append(dict(arm=('true_question_boundary','length_matched_sham_boundary')[j],step=i,threshold=th,dev=s,
            external={k:summarize(infer(n,X[k],j),vv,th) for k,vv in ext.items()}))
    return dict(seed=seed,arms=results,fit_s=time.monotonic()-start)
def main():
    p=argparse.ArgumentParser()
    for k in ('source','admit','controls','out','progress'):p.add_argument('--'+k,required=True)
    p.add_argument('--threads',type=int,required=True);p.add_argument('--steps',type=int,default=1500)
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    src={r['id']:r for r in data(a.source,SHA,True)}
    admit=json.loads(Path(a.admit).read_text());assert admit['dataset_sha256']==SHA
    cnt=json.loads(Path(a.controls).read_text());assert not Path(a.progress).exists()
    T,D,X,rejects=select(src,admit,cnt)
    v,tr,dev,h=make(T,D,X)
    journal(a.progress,'begin',train=len(T),dev=len(D),total_steps=a.steps,external={k:len(vv) for k,vv in X.items()})
    bb=bag_baseline(T,D,X);out=[]
    for seed in (37,83,109):
        r=fit(v,tr,dev,h,T,D,X,seed,a.steps,a.progress)
        journal(a.progress,'seed_closed',data=r);out.append(r);print(r,flush=True)
    # Visible cue alone cannot correctly classify both members if cue state matches.
    lex={k:summarize(torch.tensor([float(q) for _,_,p in vv for q in p]),vv,.5) for k,vv in X.items()}
    atomic_json(a.out,dict(route='punctuation_stripped_weak_label_goal_scope',train=len(T),dev=len(D),
        external={k:len(vv) for k,vv in X.items()},duplicates=rejects,bag_baseline=bb,length_only=length_baseline(T,D,X),cue_baseline=lex,rows=out,
        caveat='Offline noncommercial research on author weak labels. Excludes V446 linked-pair and V450 curated controls. No natural generalization claim; train/test parent and texts deduplicated by masked exact match, not by all template similarities.'))
if __name__=='__main__':main()
