"""Exact, numbers-masked and near-duplicate audit on pinned author splits."""
import argparse,hashlib
from pathlib import Path
import re,json
from collections import Counter,defaultdict
from unicodedata import normalize
from experiment_queue import atomic
from audit_nl4opt_bound_scope_v246 import PINS

def norm(s,masked):
    ts=re.findall(r'[a-z]+|[0-9]+(?:[,.][0-9]+)*',normalize('NFKC',s).lower())
    return [re.sub(r'^\d[\d.,]*$','<num>',t) if masked else t for t in ts]

def grams(t,k): return set(zip(*(t[j:] for j in range(k))))
def ranking(A,B,k=4):
    sg=[grams(t,k) for t in B]; inv=defaultdict(list)
    for j,g in enumerate(sg):
        for w in g: inv[w].append(j)
    top=[]
    for i,a in enumerate(A):
        aa=grams(a,k); hits=Counter()
        for w in aa:hits.update(inv.get(w,()))
        if hits:
            best=max(hits,key=lambda j:(hits[j]/(len(aa)+len(sg[j])-hits[j]),hits[j],-j))
            overlap=hits[best];sim=overlap/(len(aa)+len(sg[best])-overlap)
            containment=overlap/min(len(aa),len(sg[best]))
            top.append((round(sim,8),round(containment,8),overlap,i,best))
        else:top.append((0,0,0,i,None))
    return top

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--input',type=Path,required=True)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    content=a.input.read_bytes()
    assert hashlib.sha256(content).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    source=json.loads(content);assert len(source)==605
    aa=[r['question'] for r in source]; sans=[norm(s,True) for s in aa]; exact={tuple(norm(s,False)) for s in aa}
    result={}
    for split,h in PINS.items():
        src=(a.train/(split+'.jsonl')).read_bytes();assert hashlib.sha256(src).hexdigest()==h
        raw=[next(iter(json.loads(x).values()))['document'] for x in src.splitlines()]
        b=[norm(x,True) for x in raw]
        rank=ranking(sans,b)
        # Use only aggregates. A high shingle match by itself is not a duplicate label.
        result[split]=dict(source_roots=len(raw),literal_normalized_exact=len({tuple(norm(x,False)) for x in raw}&exact),
            number_masked_exact=len({tuple(x) for x in b}&{tuple(x) for x in sans}),
            masked_shared_4gram_seen=sum(t[2]>0 for t in rank),masked_jaccard_ge_0_25=sum(t[0]>=.25 for t in rank),
            masked_jaccard_ge_0_5=sum(t[0]>=.50 for t in rank),max_masked_jaccard=max(t[0] for t in rank),
            max_best_neighbor_containment_at_5_shared_grams=max((t[1] for t in rank if t[2]>=5),default=0))
    atomic(a.out,dict(route='independent_source_contamination_screen',optibench_roots=len(source),splits=result,
       evidence_limit='No surface overlap is not proof of source independence or prevention of pretrained exposure. Four-token Jaccard misses strong paraphrases. No raw text, author answer or model score.'))
if __name__=='__main__':main()
