"""Aggregate proScript order controls; no examples, fitting, or source text output."""
import argparse,hashlib,json
from collections import Counter,defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from random import Random
from zipfile import ZipFile
from experiment_queue import atomic
from research_rcpsp_dropped_edges_v518 import reaches
from research_proscript_source_gate_v538 import ZIP,nrm
from research_schedbench_binding_v510 import content

def eval_split(target,banned,seed):
    metrics=defaultdict(Counter); info=Counter(); distinct=set()
    for x in target:
        goal=nrm(x['scenario'])
        if goal in banned:
            info['excluded_previous_goal']+=1;continue
        E={int(i):nrm(s) for i,s in x['events'].items()}
        live=[u for u,v in E.items() if v not in ('none','',goal)]
        key=goal,tuple(sorted(E[u] for u in live))
        if len(live)<2 or len(set(key[1]))!=len(live) or key in distinct:
            info['excluded_non_unique_or_small']+=1;continue
        distinct.add(key)
        T={tuple(map(int,n.split('->'))) for n in x['gold_edges_for_prediction']}
        R=reaches(E,T)
        raw={tuple(sorted((u,v))) for u,v in T if u in live and v in live}
        stored={u:i for i,u in enumerate(live)}
        shuffled=sorted(live)
        Random(hashlib.sha256(json.dumps([seed,*key]).encode()).digest()).shuffle(shuffled)
        random_position={u:i for i,u in enumerate(shuffled)}
        D={int(k):Fraction(str(v)) for k,v in x['events_minutes'].items() if isinstance(v,(int,float)) and v>0}
        info['roots']+=1
        info['order_matches_sorted_ids']+=live==sorted(live)
        comp=[(u,v,1 if v in R[u] else -1 if u in R[v] else 0) for u,v in combinations(sorted(live),2)]
        info['partial_roots']+=any(y==0 for _,_,y in comp)
        for u,v,y in comp:
            direct=(u,v) in raw
            preds={'ascending_release_id':1,'object_iteration_order':1 if stored[u]<stored[v] else -1,
                   'seeded_shuffle_order':1 if random_position[u]<random_position[v] else -1,'always_unordered':0}
            if u in D and v in D:
                preds['shorter_duration_first']=(D[v]>D[u])-(D[v]<D[u])
            for name,ans in preds.items():
                m=metrics[name];m['total']+=1;m['three_way_correct']+=ans==y
                m['direct_count']+=direct;m['direct_correct']+=direct and ans==y
                m['ordered_count']+=y!=0;m['ordered_correct']+=y!=0 and ans==y
                m['incomparable_count']+=y==0;m['incomparable_correct']+=y==0 and ans==0
                m['transitive_only_count']+=y!=0 and not direct
                m['transitive_only_correct']+=y!=0 and not direct and ans==y
    return dict(panel=info,predictors=metrics)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--zip',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    content(a.zip,ZIP)
    with ZipFile(a.zip) as z:
        rows={k:[json.loads(l) for l in z.read(f'proscript_v1a/{k}.jsonl').splitlines()] for k in ('train','dev','test')}
    goals={k:{nrm(x['scenario']) for x in v} for k,v in rows.items()}
    result={k:eval_split(rows[k],b,540) for k,b in [('train',set()),('dev',goals['train']),('test',goals['train']|goals['dev'])]}
    atomic(a.out,dict(route='procedure_order_metadata_leakage',results=result,
      limits='Only structural/metadata outcomes. Gold is annotated reachability, not every physically possible order. Raw arc direction and transitive-only direction reported separately. Seeded permutation uses normalized events solely as seed; never fit or expose strings. Release ordering is not available to future model.'))
if __name__=='__main__':main()
