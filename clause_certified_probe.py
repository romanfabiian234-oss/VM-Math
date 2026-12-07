"""Paired supported/unclear clauses, with independent complete reference worlds."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

from clause_certified import classify,solve_typed
from clause_consensus_probe import enumerate_forward,panel

FIELDS=('payload','billing','shipping','insurance')
FORMS={
    'observed': ('{f} is confirmed, not requested.','{f}: not sought, but observed.',
                 '{f} remains measured rather than targeted.','{f}: verified instead of asked.'),
    'ask': ('{f} is requested, not confirmed.','{f}: not measured, but sought.',
            '{f} remains targeted rather than verified.','{f}: asked instead of observed.'),
    'excluded': ('{f} is neither requested nor confirmed.','{f} is neither verified nor sought.'),
}
UNKNOWN=(
    'The margin says {f} might be recorded.',
    'The remark on {f} was not attributed.',
    '{f} is quoted as verified, not the actual stated measurement.',
    '{f} may really be requested rather than confirmed.',
)


def run():
    t,cpu=perf_counter(),process_time()
    rng=random.Random(113921531)
    data={}
    for i,family in enumerate(('all_seen','one_unread','double_unread','three_unread')):
        counts=Counter(cases=0,proof=0,correct=0,allowed_given_truth_excluded=0,
                       true_status_unretained=0,unread_cases=0)
        kind='redundant' if i==0 else 'random' if i==1 else 'redundant' if i==2 else 'question'
        for j,(rows,obs,_) in enumerate(panel(64173+i*725,kind,192)):
            labels=('observed','ask','observed','excluded')
            if family=='three_unread':
                unclear={1,2,3}
            elif family=='double_unread':
                unclear={2,3}
            elif family=='one_unread':
                unclear={rng.randrange(4)}
            else:
                unclear=set()
            allowed=tuple(('observed','ask','excluded') if k in unclear else (x,)
                          for k,x in enumerate(labels))
            phr=tuple(rng.choice(UNKNOWN if k in unclear else FORMS[lbl]).format(f=f)
                      for k,(lbl,f) in enumerate(zip(labels,FIELDS)))
            got=solve_typed(rows,obs,FIELDS,phr)
            ref=enumerate_forward(rows,obs,allowed,False)
            pick=(got.target,got.value) if got.status=='proved' else None
            counts['cases']+=1
            counts['correct']+=ref==pick
            counts['proof']+=pick is not None
            counts['unread_cases']+=bool(unclear)
            counts['allowed_given_truth_excluded']+=sum(labels[k] not in classify(phr[k],FIELDS[k]) for k in unclear)
            counts['true_status_unretained']+=sum(set(classify(t,f))!=set(a)
                                                  for t,f,a in zip(phr,FIELDS,allowed))
        data[family]=dict(counts)
    return dict(panels=data,wall_s=perf_counter()-t,cpu_s=process_time()-cpu,
                peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    data=run()
    a.out.write_text(json.dumps(data,sort_keys=True,indent=2)+'\n')
    assert all(x['cases']==x['correct'] and not x['true_status_unretained'] for x in data['panels'].values())
