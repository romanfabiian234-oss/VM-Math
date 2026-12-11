"""Connect obvious repeated near-roots within the author release; no word problems exported."""
import argparse,json
from pathlib import Path
from collections import defaultdict,Counter
from hashlib import sha256
from experiment_queue import atomic
from research_held_overlap_v480 import norm,grams

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--input',type=Path,required=True);p.add_argument('--sample',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    b=a.input.read_bytes();assert sha256(b).hexdigest()=='0378fab2065e084563913340bc4cff6818a891dc06c5adc83452b40fbd18e85b'
    txt={r['index']:grams(norm(r['question'],True),4) for r in json.loads(b)}
    parent={i:i for i in txt}
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):
        x,y=sorted([root(i),root(j)]);parent[y]=x
    inv=defaultdict(list)
    for j,w in txt.items():
        for x in w:inv[x].append(j)
    edges=0
    for i,w in txt.items():
        hits=Counter()
        for x in w:hits.update(j for j in inv[x] if j<i)
        for j,num in hits.items():
            a1,b1=len(w),len(txt[j])
            if num>=8 and (num/(a1+b1-num)>=.50 or num/min(a1,b1)>=.80):
                union(i,j);edges+=1
    comps=defaultdict(list)
    for i in txt:comps[root(i)].append(i)
    seen_regions={root(x) for x in (213,598,350,589,497,94,226,579,278,140,139,303)}
    conditioned=json.loads(a.sample.read_text())['groups']
    selection={};removed={}
    for name,g in sorted(conditioned.items()):
        keep=[];drop=[]
        for i,s in g['fixed_sample']:
            r=root(i)
            if r in seen_regions:drop.append((i,'already_inspected_or_selected_cluster'))
            else:
                seen_regions.add(r);keep.append((i,s))
        selection[name]=keep;removed[name]=drop
    assert root(262)==root(586) and root(38)==root(140)
    atomic(a.out,dict(route='no_internal_root_reuse',root_clusters=len(comps),non_singleton_clusters=sum(len(c)>1 for c in comps.values()),
        largest=max(map(len,comps.values())),join_edges=edges,removed=removed,scored_candidate_roots=selection,
        note='All first-screen candidates retained except masked near-root duplicates; removal is transitive. No replacements. Some semantic duplicates may remain; source independence not proven.'))
if __name__=='__main__':main()
