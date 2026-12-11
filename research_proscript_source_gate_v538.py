"""Admit a human-authored partially ordered script corpus without training or exposing text."""
import argparse,json,re,hashlib,math
from pathlib import Path
from zipfile import ZipFile
from collections import Counter,defaultdict
from experiment_queue import atomic
from research_schedbench_binding_v510 import content
from research_rcpsp_dropped_edges_v518 import topology,reaches

ZIP='aefe0a3f8c5e4bf70bbe5cfcfbea136b82731c29c462af016466c126a1b37cf9'
BENIGN=re.compile(r'\b(?:laundry|wash clothes|pack a lunch|wash dishes|set the table|clean (?:the |a )?(?:room|bedroom|bathroom)|make (?:a )?(?:sandwich|coffee|tea)|water plants|fold clothes|wrap (?:a )?(?:gift|present))\b')
def nrm(s):return ' '.join(re.findall(r'[a-z0-9]+',s.casefold()))
def analyze(r):
    V={int(k):nrm(v) for k,v in r['events'].items()};T=[tuple(map(int,z.split('->'))) for z in r['gold_edges_for_prediction']]
    if len(set(T))!=len(T) or any(a not in V or b not in V or a==b for a,b in T) or topology(V,T) is None:return None
    D={int(k):q for k,q in r['events_minutes'].items()}
    real={u for u,v in V.items() if v not in ('none','',nrm(r['scenario']))}
    dur_complete=all(u in D and isinstance(D[u],(float,int)) and math.isfinite(D[u]) and D[u]>0 for u in real)
    rr=reaches(V,T);direct={(a,b) for a,b in T if a in real and b in real}
    cl={(a,b) for a in real for b in rr[a] if b in real}
    n=len(real)*(len(real)-1)//2
    assert n>=len(cl) and cl>=direct
    return dict(events=len(real),raw_edges=len(direct),closure_edges=len(cl),incomparable=n-len(cl),total=n,
       id_forward=sum(a<b for a,b in cl),has_all_duration=dur_complete,
       unique_event_text=len({V[k] for k in real})==len(real),root_key=(nrm(r['scenario']),tuple(sorted(V.values()))))
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True);p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    content(a.zip,ZIP);out={};keys={};goals={}
    with ZipFile(a.zip) as z:
        for s in ('train','dev','test'):
            q=[json.loads(l) for l in z.read('proscript_v1a/'+s+'.jsonl').splitlines()]
            C=Counter(); roots=set();g=set()
            for r in q:
                r0=analyze(r)
                if r0 is None:C['bad_graph']+=1;continue
                goal=nrm(r['scenario']);roots.add(r0['root_key']);g.add(goal)
                C['admitted_graph']+=1
                C['duration_complete']+=int(r0['has_all_duration'])
                C['distinct_event_names']+=int(r0['unique_event_text'])
                C['nontrivial_partial_order']+=int(r0['incomparable']>0)
                for k in ('raw_edges','closure_edges','incomparable','total','id_forward'):C[k]+=r0[k]
                C['narrow_everyday_home_whitelist']+=int(bool(BENIGN.search(goal)))
            out[s]=dict(rows=len(q),counts=C,unique_structured_roots=len(roots),unique_normalized_goals=len(g))
            keys[s]=roots;goals[s]=g
    c={}
    for x,y in [('train','dev'),('train','test'),('dev','test')]:
        c[x+'__'+y]=dict(exact_goal_overlap=len(goals[x]&goals[y]),exact_goal_with_events_overlap=len(keys[x]&keys[y]))
    atomic(a.out,dict(route='human_script_corpus_admission_gate',splits=out,cross_split_exact=c,
        notes='Source crowd annotations are a candidate independent text genre. Precedence is annotated as procedural relation, not job-shop feasibility. Event IDs are analyzed for leakage, not used for training. No source strings printed and no fit. The narrow whitelist is a screening gate, not a corpus-wide safety or license claim.'))
if __name__=='__main__':main()
