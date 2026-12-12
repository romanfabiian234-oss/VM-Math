"""Regression-only, two seeded forecasts per archived pair. No new fit."""
from d12a_historical import history,answer,score_row
from d12a_extreme_safe import GuardedExtreme,number_strings
from collections import defaultdict,Counter
from experiment_queue import atomic
import torch,json,argparse,hashlib
from pathlib import Path
def summarize(a):
    net={s:GuardedExtreme(s)for s in (37,83)};out={}
    for name,rows,_ in history():
        if name not in ('merged','natural'):continue
        by=defaultdict(list);stats={}
        for s,engine in net.items():
            results=defaultdict(list)
            for r in rows:
                t=r['prompt'];g=r['answer_index'];record=score_row(engine.probe.language,t)
                baseline=answer(engine.probe.comparator,number_strings(t),record['eligible_indices'],record['intent'])
                old=engine.probe(t);fallback=old['answer_index'] if old['status']=='candidate'else baseline
                direct=engine(t)
                z=(int(baseline==g),int(fallback==g),int(direct['answer_index']==g))
                results[r['pair_id']].append(z)
            assert len(results)==12 and all(len(p)==2 for p in results.values())
            scores={}
            for j,k in enumerate(('historical','earlier_fallback','direct_strict')):
                scores[k]=dict(correct=sum(r[j]for p in results.values()for r in p),both=sum(p[0][j]*p[1][j]for p in results.values()))
            for i,p in results.items():by[i].append(p)
            stats[s]=scores
        checks={}
        for j,tag in ((1,'earlier_fallback'),(2,'direct_strict')):
            deltas=[sum(p[0][j]*p[1][j]-p[0][0]*p[1][0] for p in pairs) for pairs in by.values()]
            checks[tag]=dict(improved_groups=sum(x>0 for x in deltas),lost_groups=sum(x<0 for x in deltas),unchanged_groups=deltas.count(0),both_seeds_correct_both_items=sum(all(p[0][j]*p[1][j] for p in pairs)for pairs in by.values()))
        out[name]=dict(per_seed=stats,paired=checks,historical_both_seeds_and_items=sum(all(p[0][0]*p[1][0]for p in pairs)for pairs in by.values()))
    assert [out['natural']['per_seed'][s]['historical']['correct']for s in (37,83)]==[5,4]
    atomic(a.out,dict(route='alias_paired_regressions',panels=out,
       note='Pre-existing reviewed regression rows, not new generalization. 12 archived pair IDs per set. both requires both items correct under one seed; both_seeds_correct_both_items requires all four decisions correct. Abstentions count as misses. No pooling of 48 correlated views as 48 independent questions.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int);p.add_argument('--out',type=Path)
    a=p.parse_args();torch.set_num_threads(a.threads);summarize(a)
