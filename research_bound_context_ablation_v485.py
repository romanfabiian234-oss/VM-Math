"""Fixed excerpt policies for direction models; no test-tuned clip length."""
import argparse,gzip,io,json,re
from pathlib import Path
from hashlib import sha256
from collections import defaultdict,Counter
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic
from research_frozen_bound_transfer_v476 import N,torch,batchpred,find_anchor,scores,tokenize
from research_clean_human_anchors_v484 import PANEL

def excerpts(text,anchor):
    t=lex(text);s=t[anchor].start()
    boundaries={0,len(text)}
    # A table newline is a context boundary, while common dotted number decimals remain one token.
    for m in re.finditer(r'[.!?](?:\s+|$)|\n+',text):
        if m.end()>0:boundaries.add(m.end())
    left=max(b for b in boundaries if b<=s);right=min(b for b in boundaries if b>s)
    inds=[i for i,x in enumerate(t) if left<=x.start() and x.start()<right]
    assert anchor in inds
    return {'full':(0,len(t)),'sentence':(min(inds),max(inds)+1),'seven_each_side':(max(0,anchor-7),min(len(t),anchor+8))}

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--input',type=Path,required=True)
    cli.add_argument('--train',type=Path,required=True);cli.add_argument('--threads',type=int,required=True);a=cli.parse_args()
    torch.set_num_threads(a.threads)
    content=a.input.read_bytes()
    assert sha256(content).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    packs=defaultdict(list)
    reduction=defaultdict(list)
    for d in json.loads(content):
        r,s=d['index'],d['question']
        if r not in PANEL:continue
        txt=tokenize(s)
        for frag,y,tag in PANEL[r]:
            i=find_anchor(s,frag)
            for k,(l,h) in excerpts(s,i).items():
                assert txt[l:h][i-l]=='<num>'
                packs[k].append((r,txt[l:h],i-l,y,tag))
                reduction[k].append(h-l)
    _,docs=build(a.train)
    counts=defaultdict(Counter)
    for _,_,cs in docs['train']:
        for i,y,l,h,p,ty in cs:counts[tuple(t[0].casefold() for t in lex(p))][y]+=1
    mapping={k:next(iter(v)) for k,v in counts.items() if len(v)==1 and k}
    def policy(t,i):
        hits=[(abs(st-i),-len(p),st,y) for p,y in mapping.items()
              for st in range(len(t)-len(p)+1) if tuple(t[st:st+len(p)])==p]
        return min(hits)[-1] if hits else 0
    preds={'nearest':{k:[policy(t,i) for r,t,i,y,tag in rows] for k,rows in packs.items()}}
    for seed in (47,83):
        for arm in ('direct','span'):
            name=f'v247-nl4opt-{arm}-{seed}';meta=json.loads(Path(f'reports/v247/{name}.json').read_text())
            ck=gzip.decompress(Path(f'reports/v247/{name}.pt.gz').read_bytes());assert sha256(ck).hexdigest()==meta['weight_sha']
            m=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True);v=m['vocab'];net=N(v);net.load_state_dict(m['state']);net.eval()
            with torch.inference_mode():preds[name]={k:batchpred(net,v,rows) for k,rows in packs.items()}
    output={}
    for name,variants in preds.items():
        def flip(prev,current):
            pairs=zip(prev,current,(q[3] for q in packs['full']))
            c=Counter()
            for p,x,y in pairs:
                c['changed']+=p!=x;c['wrong_to_right']+=p!=y and x==y;c['right_to_wrong']+=p==y and x!=y
            return dict(c)
        output[name]={k:{'metrics':scores(packs[k],pp),'vs_full':flip(variants['full'],pp)}
                      for k,pp in variants.items()}
    assert output['nearest']['full']['metrics']['total_ok']==35
    assert output['v247-nl4opt-direct-83']['full']['metrics']['total_ok']==33
    atomic(a.out,dict(route='fixed_context_ablation',score=output,
       average_tokens={k:sum(v)/len(v) for k,v in reduction.items()},
       notes='Ablation on already tested V484 panel; full results reproduced. Fragments may omit semantically needed context; no retuning, no recommendation based on this panel.'))
if __name__=='__main__':main()
