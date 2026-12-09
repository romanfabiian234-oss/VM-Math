"""Frozen conditional role selection on two overt counterfactual assertion layouts."""
import argparse,gzip,io,itertools,random,json
from pathlib import Path
from hashlib import sha256
from experiment_queue import atomic,read
def panel():
 rng=random.Random(62051)
 profiles=[(1+i%7,3+i%11) for i in range(48)]
 verbs=['gave','took','found','moved','left','shared','made']
 pairs=list(itertools.permutations(verbs,2));rng.shuffle(pairs)
 ret=[]
 for i,(a,b) in enumerate(profiles):
    a,b=a+1,b+22
    v,w=pairs[i%len(pairs)]; noun,thing=[('crates','pens'),('books','boxes'),('cups','coins')][i%3]
    p,q=('he','she') if i%2 else ('she','he')
    adv=['really','actually','indeed'][i%3]
    insertion=['on tuesday really','at noon actually','this morning indeed'][i%3]
    left=f'that {p} {v} {a} {noun} was false ; {q} {adv} {w} {b} {thing} .'
    right=f'{p} {v} {a} {noun} ; it was false that {q} {insertion} {w} {b} {thing} .'
    group=[]
    for sentence,target in [(left,0),(right,1)]:
      t=sentence.split();k=t.index('false');idx=(t.index(v),t.index(w))
      assert idx[0]<k<idx[1] and k-idx[0]==idx[1]-k
      t=tuple('<num>' if tok.isdecimal() else tok for tok in t)
      group.append((t,k,idx,target,(a,b)))
    ret.append(group)
 assert len(ret)==48 and len({tuple(z) for z in ret})==48
 return ret
def evaluate(path,groups):
 import torch
 from torch import nn
 torch.set_num_threads(1)
 raw=gzip.decompress(path.read_bytes());ref=read(path.with_name(path.name.replace('.pt.gz','.json')))
 assert sha256(raw).hexdigest()==ref['weight_sha256']
 j=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True);v=j['vocab']
 assert ref['seed']==j['seed'] and ref['arm']==j['arm']
 seq=[r for p in groups for r in p]
 coverage=sum(all(t[i] in v for i in idx) for t,k,idx,y,amount in seq)
 assert coverage==len(seq)
 em=nn.Embedding(len(v)+3,24,padding_idx=0)
 enc=nn.GRU(24,24,bidirectional=True,batch_first=True)
 h=nn.Sequential(nn.Linear(144,32),nn.GELU(),nn.Linear(32,1))
 for pref,obj in [('e.',em),('w.',enc),('h.',h)]:
    obj.load_state_dict({k[len(pref):]:x for k,x in j['state'].items() if k.startswith(pref)});obj.eval()
 l=torch.tensor([len(r[0]) for r in seq]);k=torch.tensor([r[1] for r in seq])
 x=torch.tensor([[2 if i==r[1] else v.get(t,1) for i,t in enumerate(r[0])]+[0]*(max(l).item()-len(r[0])) for r in seq])
 idx=torch.tensor([r[2] for r in seq])
 with torch.inference_mode():
    z=torch.nn.utils.rnn.pad_packed_sequence(enc(torch.nn.utils.rnn.pack_padded_sequence(em(x),l,batch_first=True,enforce_sorted=False))[0],batch_first=True)[0]
    base=z[torch.arange(len(z)),k] if j['arm']=='cue' else z.sum(1)/l[:,None]
    val=z[torch.arange(len(z))[:,None],idx];other=base[:,None,:].expand_as(val)
    pred=h(torch.cat([val,other,val*other],dim=-1)).squeeze(-1).argmax(1).tolist()
 den=lambda b,num:tuple(0 if i==b else n for i,n in enumerate(num))
 err=sum(sum(abs(x-y) for x,y in zip(den(b,amt),den(target,amt))) for b,(_,_,_,target,amt) in zip(pred,seq))
 return dict(arm=j['arm'],seed=j['seed'],word_covered=coverage,exact_left=pred[::2].count(0),exact_right=pred[1::2].count(1),
    full_groups=sum(a==0 and b==1 for a,b in zip(pred[::2],pred[1::2])),abs_count_error=err,weight_sha256=ref['weight_sha256'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--weights',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--threads',choices=[1],required=True,type=int)
 a=p.parse_args(); groups=panel();files=sorted(a.weights.glob('v232-cd-*.pt.gz'));assert len(files)==4
 metrics=[evaluate(f,groups) for f in files]
 assert len({(r['arm'],r['seed']) for r in metrics})==4
 gate=any(all(q['full_groups']>=32 and min(q['exact_left'],q['exact_right'])>=37 for q in metrics if q['arm']==arm) for arm in ('pool','cue'))
 atomic(a.out,dict(groups=48,panel_sha256=sha256(json.dumps(groups,separators=(',',':')).encode()).hexdigest(),tied_nearest_full_groups=0,tied_nearest_exact=48,gate=gate,metrics=metrics))
