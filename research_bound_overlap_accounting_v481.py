"""Correct an apparently independent external source comparison for actual overlap."""
import argparse,gzip,io,json
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
from audit_nl4opt_bound_scope_v246 import build,lex,PINS
from experiment_queue import atomic
from research_frozen_bound_transfer_v476 import N,torch,batchpred,find_anchor,scores,tokenize,PANEL
from research_held_overlap_v480 import norm,ranking

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    torch.set_num_threads(a.threads)
    original=a.input.read_bytes();assert sha256(original).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    ext=[r for r in json.loads(original) if r['index'] in PANEL]
    all_exact=defaultdict(set); all_masked=defaultdict(set); near=defaultdict(dict)
    vocab_data,R=build(a.train)
    masked=[norm(x['question'],True) for x in ext]
    for split,sha in PINS.items():
        raw=(a.train/(split+'.jsonl')).read_bytes();assert sha256(raw).hexdigest()==sha
        roots=[next(iter(json.loads(l).values()))['document'] for l in raw.splitlines()]
        full={tuple(norm(t,False)) for t in roots}; ms=[norm(t,True) for t in roots]; md={tuple(t) for t in ms}
        for x,tx,res in zip(ext,masked,ranking(masked,ms)):
            idx=x['index']
            if tuple(norm(x['question'],False)) in full:all_exact[idx].add(split)
            if tuple(tx) in md:all_masked[idx].add(split)
            near[idx][split]=res[0]
    unmasked={tuple(x['question'].casefold().split()) for x in ext}
    membership=defaultdict(int)
    for x in ext:
        n=x['index']
        if all_exact[n]:membership['literal_match_roots']+=1
        if all_masked[n]:membership['masked_match_roots']+=1
        if max(near[n].values())>=.50:membership['Jaccard_half_roots']+=1
        for split in all_exact[n]:membership['exact_'+split]+=1
    kept={x['index'] for x in ext if not all_masked[x['index']] and max(near[x['index']].values())<.50}
    rows=[]
    for x in ext:
        rid=x['index']
        if rid in kept: rows.extend((rid,tokenize(x['question']),find_anchor(x['question'],frag),y,tag) for frag,y,tag in PANEL[rid])
    map0=defaultdict(Counter)
    for _,_,cs in R['train']:
        for i,y,st,en,phrase,kind in cs:map0[tuple(t[0].casefold() for t in lex(phrase))][y]+=1
    M={k:next(iter(v)) for k,v in map0.items() if len(v)==1 and k}
    def ref(t,i):
        xs=[(abs(st-i),-len(p),st,y) for p,y in M.items()
             for st in range(len(t)-len(p)+1) if tuple(t[st:st+len(p)])==p]
        return min(xs)[-1] if xs else 0
    result={'old_nearest':scores(rows,[ref(t,i) for rid,t,i,y,tag in rows])}
    for seed in (47,83):
        for arm in ('direct','span'):
            name=f'v247-nl4opt-{arm}-{seed}';meta=json.loads(Path(f'reports/v247/{name}.json').read_text())
            ck=gzip.decompress(Path(f'reports/v247/{name}.pt.gz').read_bytes());assert sha256(ck).hexdigest()==meta['weight_sha']
            m=torch.load(io.BytesIO(ck),map_location='cpu',weights_only=True);v=m['vocab'];net=N(v);net.load_state_dict(m['state']);net.eval()
            with torch.inference_mode():result[name]=scores(rows,batchpred(net,v,rows))
    atomic(a.out,dict(route='contamination_correction_in_panel',root_count=len(ext),filtered_root_count=len(kept),
       filtered_anchors=len(rows),overlap_counts=dict(membership),exact_or_masked_confirmed={str(x):sorted(v) for x,v in all_masked.items() if v},
       kept_root_ids=sorted(kept),rechecked_filtered_counts=result,
       notes='Do not treat V476 full panel as independent. Dropped all number-masked exact overlaps and masked Jaccard >= .50 before scoring. Remaining mini-panel is descriptive only, not proof of no exposure.'))
if __name__=='__main__':main()
