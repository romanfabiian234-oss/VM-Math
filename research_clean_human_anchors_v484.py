"""Manually instantiated candidate anchors, score blind to released answer values."""
import argparse,gzip,io,json,re
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic
from research_frozen_bound_transfer_v476 import N,torch,batchpred,find_anchor,scores,tokenize

PANEL={
 262:[('200 acres of land',0,'implicit'),('35,000 gallons',0,'explicit'),('8000 person-hours',0,'explicit')],
 500:[('20,000 advertising budget',0,'implicit')],
 393:[('14,000 is available',0,'implicit')],
 85:[('120 units of raw material are available',0,'implicit')],
 239:[('12 kg',0,'explicit')],
 543:[('100 rollers per week',0,'implicit'),('160 hours of gear',0,'implicit'),('40 hours of polishing time available',0,'implicit')],
 108:[('1550, 1450',0,'implicit'),('1450, 1150',0,'implicit'),('1150. The cost',0,'implicit')],
 305:[('20% in municipal',0,'explicit'),('30% invested',1,'explicit')],
 33:[('0.5% above',0,'explicit'),('10% and 10.5%',1,'explicit'),('10.5%;',0,'explicit'),('8% and 8.5%',1,'explicit'),('8.5%;',0,'explicit'),('12% and 12.5%',1,'explicit'),('12.5%).',0,'explicit')],
 200:[('800 alarm valves',0,'explicit'),('1000 per week',0,'explicit'),('900 alarm valves',1,'explicit'),('600 alarm valves',1,'explicit')],
 75:[('150 hours of labor',0,'implicit'),('160 sq yd of cloth',0,'implicit')],
 483:[('300 and small wood',0,'implicit'),('500. The goal',0,'implicit')],
 566:[('0.5mg',1,'implicit'),('15mg',1,'implicit'),('4g',1,'implicit')],
 20:[('15 minutes (driving time)',0,'explicit')],
 156:[('300 personal contacts',0,'explicit'),('20 volunteer hours',0,'implicit'),('40 volunteer hours',0,'implicit')],
 587:[('120 units of glue 1',1,'explicit'),('150 units of glue 2',1,'explicit'),('200 units of glue 3',1,'explicit')],
 131:[('40 percent of the money',0,'explicit'),('10,000 into an oil',1,'explicit')],
}
OMIT={137:'same facts as 393',420:'same task as 108',399:'same allocation as 305',216:'word numerals outside anchor model',487:'fractional quantity and derived bounds'}

def main():
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--input',type=Path,required=True)
    cli.add_argument('--sample',type=Path,required=True);cli.add_argument('--train',type=Path,required=True)
    cli.add_argument('--threads',type=int,required=True);a=cli.parse_args()
    torch.set_num_threads(a.threads)
    original=a.input.read_bytes();assert sha256(original).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    expected={i for xs in json.loads(a.sample.read_text())['scored_candidate_roots'].values() for i,j in xs}
    assert set(PANEL)|set(OMIT)==expected and not (set(PANEL)&set(OMIT))
    ext=[]
    for r in json.loads(original):
        idx=r['index']
        if idx in PANEL:
            t=r['question'];tokens=tokenize(t)
            assert len(tokens)<=450
            for frag,y,tag in PANEL[idx]:
                j=find_anchor(t,frag)
                ext.append((idx,tokens,j,y,tag))
    assert len(ext)==42 and len({(r,i) for r,t,i,y,tag in ext})==len(ext)
    _,D=build(a.train);C=defaultdict(Counter)
    for rid,w,cs in D['train']:
        for m,y,l,r,q,kind in cs:C[tuple(t[0].casefold() for t in lex(q))][y]+=1
    mapping={k:next(iter(v)) for k,v in C.items() if len(v)==1 and k}
    def nearest(t,i):
        s=[(abs(st-i),-len(p),st,y) for p,y in mapping.items()
           for st in range(len(t)-len(p)+1) if tuple(t[st:st+len(p)])==p]
        return min(s)[-1] if s else 0
    output={'nearest':scores(ext,[nearest(t,i) for rid,t,i,y,tag in ext]),'all_upper':scores(ext,[0]*len(ext))}
    for seed in (47,83):
        for arm in ('direct','span'):
            name=f'v247-nl4opt-{arm}-{seed}';meta=json.loads(Path(f'reports/v247/{name}.json').read_text())
            ck=gzip.decompress(Path(f'reports/v247/{name}.pt.gz').read_bytes());assert sha256(ck).hexdigest()==meta['weight_sha']
            m=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True);v=m['vocab'];net=N(v);net.load_state_dict(m['state']);net.eval()
            with torch.inference_mode():output[name]=scores(ext,batchpred(net,v,ext))
    atomic(a.out,dict(route='frozen_filtered_human_panel',eligible_roots=len(PANEL),anchors=len(ext),excluded=OMIT,metrics=output,
        note='Indices frozen before predictions; no replacements; exact/coarse text screening plus manual semantic near-root handling; no result-map access, no chosen threshold adjustment. This diagnostic is not a broad generalization estimate.'))
if __name__=='__main__':main()
