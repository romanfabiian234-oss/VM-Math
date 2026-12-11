"""Manually instantiated candidate anchors, score blind to released answer values."""
import argparse,gzip,io,json,re
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
from audit_nl4opt_bound_scope_v246 import build,lex
from experiment_queue import atomic
from research_frozen_bound_transfer_v476 import N,torch,batchpred,find_anchor,scores,tokenize

PANEL={20: [(46, 0, 'explicit')],
 33: [(277, 0, 'explicit'),
      (289, 1, 'explicit'),
      (292, 0, 'explicit'),
      (301, 1, 'explicit'),
      (304, 0, 'explicit'),
      (313, 1, 'explicit'),
      (316, 0, 'explicit')],
 75: [(104, 0, 'implicit'), (109, 0, 'implicit')],
 85: [(60, 0, 'implicit')],
 108: [(96, 0, 'implicit'), (98, 0, 'implicit'), (100, 0, 'implicit')],
 131: [(35, 0, 'explicit'), (50, 1, 'explicit')],
 156: [(62, 0, 'explicit'), (92, 0, 'implicit'), (99, 0, 'implicit')],
 200: [(42, 0, 'explicit'),
       (53, 0, 'explicit'),
       (66, 1, 'explicit'),
       (78, 1, 'explicit')],
 239: [(18, 0, 'explicit')],
 262: [(4, 0, 'implicit'), (51, 0, 'explicit'), (73, 0, 'explicit')],
 305: [(51, 0, 'explicit'), (74, 1, 'explicit')],
 393: [(93, 0, 'implicit')],
 483: [(104, 0, 'implicit'), (110, 0, 'implicit')],
 500: [(5, 0, 'implicit')],
 543: [(129, 0, 'implicit'), (137, 0, 'implicit'), (144, 0, 'implicit')],
 566: [(313, 1, 'implicit'), (333, 1, 'implicit'), (352, 1, 'implicit')],
 587: [(128, 1, 'explicit'), (136, 1, 'explicit'), (145, 1, 'explicit')]}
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
