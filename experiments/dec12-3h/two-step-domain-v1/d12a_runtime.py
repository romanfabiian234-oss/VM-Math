"""Research-only, CPU, two-hop language-to-candidate API. Does not solve arbitrary prose.

The scorer is blinded to numeric magnitude. Checked mode *separately* rejects
invalid exact-integer divisions and zero divisors. Supported grammar is
((x[i] OP[u] x[j]) OP[v] x[k]) on distinct physical slots. This is NOT
certification that natural language asks for the predicted formula.
Private archives must be verified against an independently trusted SHA-256
before loading. Python 3.10+, torch, numpy. No application-state imports.
"""
from pathlib import Path
from functools import lru_cache
from itertools import permutations,product
import io,hashlib,json,re,zlib
import torch,numpy as np
from torch import nn
from torch.nn import functional as F

OP='+-*/'
TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?|\d+|[^\w\s]",re.I)
def parse(prompt):
    if type(prompt) is not str or not 1<=len(prompt)<=2048:raise ValueError('prompt length')
    prompt=prompt.replace('’',"'")
    if not prompt.isascii() or re.search(r'[A-Za-z_]\d|\d[A-Za-z_]|\d[.,:/-]\d|(?<!\d)-\s*\d|\d\s*%|[\x00-\x08]',prompt):
        raise ValueError('unsupported number form')
    words=TOKEN.findall(prompt.lower())
    ns=tuple(int(s) for s in words if s.isdigit())
    return tuple('<n>' if s.isdigit() else s for s in words),ns

def validate(tokens,ns):
    if not 3<=len(ns)<=6 or any(type(i) is not int or not 0<=i<=999999 for i in ns):
        raise ValueError('need 3-6 unsigned <=6-digit physical slots')
    if len(tokens)>150 or tokens.count('<n>')!=len(ns) or any(type(t) is not str or not t or len(t)>256 or any(ch.isdigit() for ch in t) for t in tokens):
        raise ValueError('incorrect masked token or numeral count')
def apply(a,o,b):
    if o==0:return a+b
    if o==1:return a-b
    if o==2:return a*b
    if o==3:return a//b if b and a%b==0 else None
    raise ValueError('invalid operation')
def execute(ns,p):
    if len(p)!=5 or any(type(t)is not int for t in p) or len(set(p[:3]))!=3 or any(t<0 or t>=len(ns) for t in p[:3]):raise ValueError('invalid plan')
    i,j,k,u,v=p;y=apply(ns[i],u,ns[j])
    return None if y is None else apply(y,v,ns[k])
@lru_cache(maxsize=4096)
def grams(w):
    s='^'+w+'$'
    g=[1+zlib.crc32(s[j:j+3].encode())%1023 for j in range(min(8,max(1,len(s)-2)))]
    return g+[0]*(8-len(g))
class Engine(nn.Module):
    def __init__(self,words):
        super().__init__()
        self.v=words
        self.word=nn.Embedding(len(words)+2,48,padding_idx=0)
        self.part=nn.Embedding(1024,24,padding_idx=0)
        self.enc=nn.GRU(73,48,batch_first=True,bidirectional=True)
        self.slot=nn.Sequential(nn.Linear(288,64),nn.LayerNorm(64),nn.GELU())
        self.pair=nn.Sequential(nn.Linear(256,64),nn.GELU(),nn.Linear(64,36))
        self.end=nn.Sequential(nn.Linear(64,64),nn.GELU(),nn.Linear(64,36))
    @classmethod
    def from_archive(cls,blob,digest):
        if type(blob) is not bytes or not 0<len(blob)<=10000000 or hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError('unverified archive')
        with np.load(io.BytesIO(blob),allow_pickle=False) as doc:
            words=json.loads(doc['vocab'].tobytes().decode())
            if type(words) is not list or not 1<=len(words)<=20000 or not all(type(w) is str for w in words) or words!=sorted(set(words)):
                raise ValueError('unexpected vocabulary')
            model=cls({w:i+2 for i,w in enumerate(words)})
            state={};seen={'vocab'}
            for k,q in model.state_dict().items():
                a=doc[k];seen.add(k)
                if a.shape!=tuple(q.shape) or a.dtype not in (np.float32,np.float16,np.int8):raise ValueError('weight schema')
                w=torch.from_numpy(a).float()
                if a.dtype==np.int8:
                    scale=doc[k+'.scale'];seen.add(k+'.scale')
                    if a.ndim!=2 or scale.shape!=(a.shape[0],1) or scale.dtype!=np.float32 or not (scale>0).all():raise ValueError('invalid scales')
                    w*=torch.from_numpy(scale)
                if not torch.isfinite(w).all():raise ValueError('nonfinite weight')
                state[k]=w
            if set(doc.files)!=seen or len(doc.files)!=len(seen):raise ValueError('unexpected key')
        model.load_state_dict(state)
        return model.eval()
    @torch.inference_mode()
    def candidates(self,rows,fast=True):
        if not 1<=len(rows)<=128:raise ValueError('batch size')
        for tokens,values in rows:validate(tokens,values)
        b=len(rows);lengths=[len(t) for t,_ in rows];width=max(lengths);n=max(len(ns) for _,ns in rows)
        word=[];char=[];pos=[];qmask=[]
        for t,ns in rows:
            pad=width-len(t)
            word.append([self.v.get(w,1) for w in t]+[0]*pad)
            char.append([grams(w) for w in t]+[[0]*8]*pad)
            pos.append([j for j,w in enumerate(t) if w=='<n>']+[0]*(n-len(ns)))
            st=max((j+1 for j,c in enumerate(t[:-1]) if c in ('.','!','?')),default=0)
            qmask.append([0]*st+[1]*(len(t)-st)+[0]*pad)
        x=torch.tensor(word);q=torch.tensor(qmask,dtype=torch.bool);c=torch.tensor(char)
        z=F.embedding_bag(c.view(b*width,8),self.part.weight,mode='mean',padding_idx=0).view(b,width,-1)
        inp=torch.cat([self.word(x),z,q.float().unsqueeze(-1)],dim=-1)
        if fast and min(lengths)==width:
            y,_=self.enc(inp)
        else:
            packed=nn.utils.rnn.pack_padded_sequence(inp,lengths,batch_first=True,enforce_sorted=False)
            encoded,_=self.enc(packed)
            y,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True,total_length=width)
        def pool(z):return ((y*z[...,None]).sum(1)/z.sum(1).clamp_min(1)[:,None])[:,None,:].expand(-1,n,-1)
        slots=self.slot(torch.cat([y[torch.arange(b)[:,None],torch.tensor(pos)],pool(q),pool(x.ne(0))],dim=-1))
        a=slots[:,:,None,:].expand(-1,-1,n,-1);d=slots[:,None,:,:].expand(-1,n,-1,-1)
        first=self.pair(torch.cat([a,d,a-d,a*d],-1)).reshape(b,n*n*4,9)
        last=self.end(slots).reshape(b,n*4,9)
        z=first[:,:,0,None]+last[:,None,:,0]+torch.bmm(first[:,:,1:],last[:,:,1:].transpose(1,2))*(8**-.5)
        if not torch.isfinite(z).all():raise ValueError('nonfinite score')
        out=[]
        for row,(_,ns) in enumerate(rows):
            plans,ids=indices(len(ns),n);view=z[row].reshape(-1)[ids]
            free=plans[int(view.argmax())]
            # Exact-integer solver can reject candidates in descending score order.
            # Stable order is required for equal maxima.
            if execute(ns,free) is not None:chosen=free
            else:
                order=torch.argsort(view,descending=True,stable=True).tolist()
                chosen=next(p for j in order if execute(ns,p:=plans[j]) is not None)
            out.append(dict(status='research_candidate',free=free,checked=chosen,answer=execute(ns,chosen)))
        return out
    def predict(self,prompt):
        try:return self.candidates([parse(prompt)])[0]
        except ValueError as e:return dict(status='abstain',reason=str(e))
@lru_cache(maxsize=12)
def indices(m,n):
    plans=tuple((*p,u,v) for p in permutations(range(m),3) for u,v in product(range(4),repeat=2))
    return plans,torch.tensor([((i*n+j)*4+u)*(4*n)+4*k+v for i,j,k,u,v in plans])
def export(model,v,codec='fp32'):
    if codec not in ('fp32','fp16','q8_embedding','q8_matrix'):raise ValueError('codec')
    if v!={w:i+2 for i,w in enumerate(sorted(v))}:raise ValueError('expected sorted vocabulary')
    arrays={'vocab':np.frombuffer(json.dumps(sorted(v),separators=(',',':')).encode(),dtype=np.uint8)}
    for k,t in model.state_dict().items():
        x=t.detach().float().cpu()
        if (codec=='q8_matrix' and x.ndim==2) or (codec=='q8_embedding' and k in ('word.weight','part.weight')):
            s=x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127
            arrays[k+'.scale']=s.numpy();arrays[k]=(x/s).round().clamp(-127,127).to(torch.int8).numpy()
        else:arrays[k]=x.numpy().astype(np.float16 if codec=='fp16' else np.float32)
    b=io.BytesIO();np.savez_compressed(b,**arrays)
    return b.getvalue()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('digest');p.add_argument('prompt')
    a=p.parse_args();torch.set_num_threads(1)
    print(json.dumps(Engine.from_archive(a.file.read_bytes(),a.digest).predict(a.prompt)))
