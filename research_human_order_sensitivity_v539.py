"""Timing sensitivity of human-authored procedural DAGs, not a learned experiment."""
import argparse,json,math
from pathlib import Path
from zipfile import ZipFile
from collections import defaultdict,Counter
from fractions import Fraction as F
from experiment_queue import atomic
from research_schedbench_binding_v510 import content
from research_rcpsp_dropped_edges_v518 import topology
from research_proscript_source_gate_v538 import ZIP,nrm,analyze

def fast(d,T):
    o=topology(d,T); assert o is not None
    incoming=defaultdict(list)
    for u,v in T:incoming[v].append(u)
    z={}
    for u in o:z[u]=max([0]+[z[k] for k in incoming[u]])+d[u]
    return max(z.values())
def independent(d,T):
    a=dict(d)
    for _ in d:
        b=dict(a)
        for u,v in T: b[v]=max(b[v],a[u]+d[v])
        if b==a:break
        a=b
    return max(a.values())

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--threads',type=int,required=True);a=p.parse_args()
    content(a.zip,ZIP);o=Counter();ratios=[]
    with ZipFile(a.zip) as arc:
        def read(k):return [json.loads(l) for l in arc.read(f'proscript_v1a/{k}.jsonl').splitlines()]
        old={nrm(x['scenario']) for k in ('train','dev') for x in read(k)}
        target=read('test')
        for x in target:
            if nrm(x['scenario']) in old:o['prior_split_goal_reused']+=1;continue
            r=analyze(x)
            if not r or not r['has_all_duration']:continue
            real={int(k) for k,y in x['events'].items() if nrm(y) not in ('none','',nrm(x['scenario']))}
            if not real:continue
            d={int(k):F(str(x['events_minutes'][k])) if int(k) in real else F(0) for k in x['events']}
            T={tuple(map(int,n.split('->'))) for n in x['gold_edges_for_prediction']}
            z=fast(d,T);assert z==independent(d,T)
            seq=sum(d.values());assert z<=seq
            changed=False
            for u,v in sorted(T):
                if u not in real or v not in real:continue
                y=fast(d,T-{(u,v)})
                assert y==independent(d,T-{(u,v)}) and y<=z
                if y<z:o['duration_sensitive_edge_removals']+=1;changed=True
                o['removals_checked']+=1
            o['complete_duration_disjoint_goal']+=1;o['roots_sensitive_to_at_least_one_removal']+=changed
            o['some_ideal_parallelism']+=z<seq
            ratios.append(float(z/seq))
    atomic(a.out,dict(route='human_procedural_edge_sensitivity',counts=o,mean_parallel_to_serial=sum(ratios)/len(ratios),
      notes='Preserve zero-duration start/end and calculate earliest ideal precedence-only bound in two independent procedures. No assertion about the dataset\'s separate estimated total duration or realistic resource-constrained schedules. Strictly numeric controls using annotated durations; no source text, no model fit.'))
if __name__=='__main__':main()
