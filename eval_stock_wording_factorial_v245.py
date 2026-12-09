"""Frozen word/syntax cross on fresh exact stock-denotation groups."""
import argparse,gzip,io,json,random
from collections import Counter
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic,read
A=('depot {d} {v} {n} items as scheduled .','the note denies that depot {d} {v} {n} items .','the dispatcher could not confirm whether depot {d} {v} {n} items .')
B=('as scheduled depot {d} {v} {n} items .','that depot {d} {v} {n} items , the note denies .','whether depot {d} {v} {n} items , the dispatcher could not confirm .')
LEX={'items':'parcels','scheduled':'planned','note':'memorandum','dispatcher':'coordinator'}
def design():
 rng=random.Random(173409);cells={}
 for _ in range(100):
    nums=rng.sample(list(range(101,224)),3);ix=rng.sample(range(3),3)
    dep=rng.sample(['rho','tau','mu','nu'],2)
    roles=[(dep[0],rng.randrange(2),None),(dep[0],rng.randrange(2),rng.randrange(2)),(dep[1],rng.randrange(2),rng.randrange(3))]
    for n,skins in [('base',A),('syntax',B)]:
        for word in (False,True):
            parts=cells.setdefault(n+('_lex' if word else ''),[]);group=[]
            for flip in range(3):
                t=[];ind=[];tag=[];val=[]
                for i in ix:
                    d,ve,s=roles[i];s=flip if s is None else s
                    noun=nums[i]; z=skins[s].format(d=d,v=['received','sent'][ve],n=noun).split()
                    if word:z=[LEX.get(k,k) for k in z]
                    ind.append(len(t)+z.index(str(noun))); z[z.index(str(noun))]='<num>';t+=z
                    val.append(noun);tag.append(0 if d!=dep[0] else 1 if s==1 else 2 if s==2 else 3+ve)
                t+=f'what was the net stock change for depot {dep[0]} ?'.split()
                y=sum(v*((k==3)-(k==4)) for k,v in zip(tag,val))
                group.append((t,ind,val,tag,2 in tag,y))
            parts.append(group)
 for (a,b,c,d) in zip(*cells.values()):
    for rows in zip(a,b,c,d):assert all(r[2:]==rows[0][2:] for r in rows)
 return cells
def evaluate(file,g):
 import torch
 from torch import nn
 torch.set_num_threads(1)
 raw=gzip.decompress(file.read_bytes()); verify=read(file.with_name(file.name.replace('.pt.gz','.json')))
 assert sha256(raw).hexdigest()==verify['weights_sha256']
 w=torch.load(io.BytesIO(raw),weights_only=True,map_location='cpu');v=w['vocab']
 assert (w['arm'],w['seed'])==(verify['arm'],verify['seed'])
 e=nn.Embedding(len(v)+7,25,padding_idx=0);r=nn.GRU(25,28,bidirectional=True,batch_first=True)
 h=nn.Sequential(nn.Linear(112,40),nn.GELU(),nn.Linear(40,5))
 for pref,net in [('e.',e),('r.',r),('head.',h)]:
    net.load_state_dict({k[len(pref):]:x for k,x in w['model'].items() if k.startswith(pref)});net.eval()
 names={'rho','tau','mu','nu'}
 def pack(seq):
    l=[len(b[0]) for b in seq];ret=[]
    for row in seq:
        local={};it=[]
        for w in row[0]:
            if w in names:
                if w not in local:local[w]=len(local)+len(v)+3
                it.append(local[w])
            else:it.append(v.get(w,1))
        ret.append(it+[0]*(max(l)-len(it)))
    return torch.tensor(ret),torch.tensor(l),torch.tensor([b[1] for b in seq])
 o={}
 for k,rows in g.items():
    expected_oov=bool(k.endswith('_lex'))
    c=Counter()
    with torch.inference_mode():
        for start in range(0,len(rows),10):
            block=[b for grp in rows[start:start+10] for b in grp]
            assert all(bool(set(b[0])-set(v)-names)==expected_oov for b in block)
            c['oov_words']+=sum(sum(w not in v and w not in names for w in b[0]) for b in block)
            it,n,idx=pack(block)
            z=torch.nn.utils.rnn.pad_packed_sequence(r(torch.nn.utils.rnn.pack_padded_sequence(e(it),n,batch_first=True,enforce_sorted=False))[0],batch_first=True)[0]
            ix=torch.arange(len(z));y=z[ix[:,None],idx];query=z[ix,n-3][:,None,:].expand_as(y)
            pred=h(torch.cat([y,query],-1)).argmax(-1).tolist()
            ok=[]
            for pp,(_,_,vv,tt,u,num) in zip(pred,block):
                uncertain=2 in pp; predicted=sum(vv*((rr==3)-(rr==4)) for rr,vv in zip(pp,vv))
                good=(u and uncertain) or(not u and not uncertain and predicted==num)
                ok.append(good);c['single_correct']+=good
                c['known_to_unknown']+=not u and uncertain;c['unknown_to_number']+=u and not uncertain
                for rr,yy in zip(pp,tt):
                    c[f'role_{yy}_pred_{rr}']+=1
                    c['relevance_exact']+=(rr==0)==(yy==0)
                    if yy in (3,4):c['sign_exact']+=rr==yy
            c['all_three']+=sum(all(ok[i:i+3]) for i in range(0,len(ok),3))
    o[k]=dict(c,groups=100)
 return dict(arm=w['arm'],seed=w['seed'],cells=o,weight_sha=verify['weights_sha256'])
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('models','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=[1]);a=p.parse_args()
 g=design();f=sorted(a.models.glob('v244-stock-*.pt.gz'));assert len(f)==4
 atomic(a.out,dict(metrics=[evaluate(x,g) for x in f],group_sha=sha256(json.dumps(g,separators=(',',':')).encode()).hexdigest()))
