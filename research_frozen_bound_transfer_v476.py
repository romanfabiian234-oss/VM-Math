"""Frozen V247 direction parser on hand-verified external numeric anchors.
No author answer keys, weight updates, threshold fitting, or natural-language solver claims.
"""
import argparse,gzip,io,json,re
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic
import torch
from torch import nn

class N(nn.Module):
    def __init__(self,v):
        super().__init__()
        self.e=nn.Embedding(len(v)+2,32,padding_idx=0)
        self.c=nn.Conv1d(32,32,5,padding=2)
        self.att=nn.Sequential(nn.Linear(97,32),nn.Tanh(),nn.Linear(32,1))
        self.out=nn.Sequential(nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,t,k):
        e=self.e(t);z=torch.tanh(self.c(e.transpose(1,2)).transpose(1,2)+e)
        q=z[torch.arange(len(k)),k];qx=q[:,None,:].expand_as(z)
        dist=((torch.arange(t.shape[1])[None,:]-k[:,None])/20).clamp(-5,5).unsqueeze(-1)
        s=self.att(torch.cat([z,qx,z*qx,dist],-1)).squeeze(-1).masked_fill(t==0,-1e5)
        p=s.softmax(-1)
        return self.out(torch.cat([(z*p[:,:,None]).sum(1),q],-1)).squeeze(-1),p

# Anchors are reviewed numeric token positions; no source excerpts distributed.
# Positions fixed before model scores. An explicit cue directly expresses the bound;
# implicit includes coordinated quantities or an independently read resource-cap sentence.
PANEL={94: [(69, 0, 'explicit'), (86, 1, 'explicit'), (89, 1, 'implicit')],
 139: [(42, 0, 'explicit'), (45, 0, 'implicit'), (171, 0, 'explicit')],
 140: [(83, 0, 'implicit'), (89, 0, 'implicit'), (100, 0, 'explicit')],
 213: [(15, 0, 'explicit'), (20, 0, 'implicit'), (48, 0, 'implicit')],
 226: [(153, 1, 'explicit'), (160, 1, 'explicit'), (167, 1, 'explicit')],
 303: [(22, 1, 'explicit'), (27, 1, 'implicit')],
 350: [(114, 0, 'implicit'), (119, 0, 'implicit')],
 497: [(18, 0, 'implicit'), (27, 1, 'explicit')],
 589: [(34, 0, 'explicit'), (68, 1, 'explicit'), (74, 0, 'explicit')],
 598: [(75, 0, 'implicit'), (81, 0, 'implicit'), (87, 0, 'implicit')]}

def tokenize(s):
    return [re.sub(r'^\d[\d.,]*$','<num>',t[0].casefold()) for t in lex(s)]

def find_anchor(s,frag):
    if type(frag) is int:
        assert 0<=frag<len(tokenize(s)) and tokenize(s)[frag]=='<num>'
        return frag
    matches=list(re.finditer(r'(?<![\d.,])'+re.escape(frag),s,flags=re.I))
    assert len(matches)==1,(frag,[m.start() for m in matches])
    start=matches[0].start()
    tokens=lex(s)
    idx=[i for i,x in enumerate(tokens) if x.start()==start]
    assert len(idx)==1 and re.fullmatch(r'\d+(?:[.,]\d+)*',tokens[idx[0]][0])
    return idx[0]

def batchpred(net,v,rows):
    predictions=[]
    for j in range(0,len(rows),16):
        rr=rows[j:j+16];maxlen=max(len(t) for r,t,i,y,tag in rr)
        mat=[[v.get(x,1) for x in t]+[0]*(maxlen-len(t)) for r,t,i,y,tag in rr]
        k=[i for r,t,i,y,tag in rr]
        logits,_=net(torch.tensor(mat),torch.tensor(k))
        predictions.extend((logits>=0).to(torch.int64).tolist())
    return predictions

def scores(rows,pred):
    by=defaultdict(list); result=Counter()
    for (rid,t,i,y,tag),x in zip(rows,pred):
        for cat in (tag,'lower' if y else 'upper','total'):
            result[cat+'_n']+=1;result[cat+'_ok']+=int(x==y)
        by[rid].append((y,x==y))
    result['root_count']=len(by)
    result['all_anchors_correct_roots']=sum(all(ok for y,ok in a) for a in by.values())
    result['mixed_roots_total']=sum(len({y for y,ok in a})==2 for a in by.values())
    result['mixed_roots_correct']=sum(len({y for y,ok in a})==2 and all(ok for y,ok in a) for a in by.values())
    return dict(result)

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--input',type=Path,required=True);cli.add_argument('--train',type=Path,required=True)
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);a=cli.parse_args()
    torch.set_num_threads(a.threads)
    s,data=build(a.train); assert s['admitted']
    test=[(rid,t,i,y,'old_holdout') for rid,t,cs in data['test'] for i,y,*_ in cs]
    phrase_counts=defaultdict(Counter)
    for _,_,cs in data['train']:
        for _,y,_,_,phrase,_ in cs:
            phrase_counts[tuple(t[0].casefold() for t in lex(phrase))][y]+=1
    phrase_map={k:next(iter(v)) for k,v in phrase_counts.items() if len(v)==1 and len(k)>0}
    def nearest(t,i):
        candidates=[(abs(st-i),-len(p),st,y) for p,y in phrase_map.items()
                    for st in range(len(t)-len(p)+1) if tuple(t[st:st+len(p)])==p]
        return min(candidates)[-1] if candidates else 0

    raw=a.input.read_bytes()
    assert sha256(raw).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    external=[]
    for row in json.loads(raw):
        rid=row['index']
        if rid not in PANEL:continue
        t=tokenize(row['question'])
        assert len(t)<=250
        external.extend((rid,t,find_anchor(row['question'],frag),y,tag) for frag,y,tag in PANEL[rid])
    assert len(external)==sum(len(x) for x in PANEL.values())==27
    result={'none_is_lower':scores(external,[0]*len(external)),
            'training_nearest_cue':scores(external,[nearest(t,i) for r,t,i,y,tag in external])}
    assert sum(x==r[3] for r,x in zip(test,[nearest(t,i) for r,t,i,y,g in test]))==208
    parity={}
    for seed in (47,83):
        for arm in ('direct','span'):
            name=f'v247-nl4opt-{arm}-{seed}'
            meta=json.loads(Path(f'reports/v247/{name}.json').read_text())
            ck=gzip.decompress(Path(f'reports/v247/{name}.pt.gz').read_bytes())
            assert sha256(ck).hexdigest()==meta['weight_sha']
            payload=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True)
            assert payload['seed']==seed and payload['arm']==arm
            v=payload['vocab']; model=N(v);model.load_state_dict(payload['state']);model.eval()
            with torch.inference_mode():
                old=scores(test,batchpred(model,v,test)); now=scores(external,batchpred(model,v,external))
            for y,tag in [(0,'upper'),(1,'lower')]:assert old[tag+'_ok']==meta['metrics'][f'correct_{y}']
            parity[name]=old['total_ok'];result[name]=now
    atomic(a.out,dict(route='frozen_domain_transfer_numeric_anchors',roots=len(PANEL),external_anchors=len(external),
       parity_220=parity,metrics=result,notes='Descriptive an inspected mini-panel from an independent benchmark. Grounded numeric anchors are provided; no answer-key use, no model selection, no qualifier or optimization performance claim.'))
if __name__=='__main__':main()
