from d12a_alias_guard_scope import *
from d12a_extreme_safe import check,GuardedExtreme
import json
def run(a):
    ref=json.loads(a.pre.read_bytes());assert ref['admitted'] and ref['results']==tally(bind)
    after=tally(check);assert all(not row['admitted'] and not row['error'] for row in after.values())
    stats={}
    for seed in (37,83):
        net=GuardedExtreme(seed)
        for _,q in synthetic():assert net(q)['status']=='abstain'
        by={}
        for name,rows in panels():
            counts=Counter()
            for r in rows:
                prior=net.probe(r['prompt']);new=net(r['prompt']);gold=r['answer_index']
                assert new['status']=='abstain'or new==prior
                counts.update(n=1,old_used=prior['status']=='candidate',new_used=new['status']=='candidate',
                   old_exact=prior['answer_index']==gold,new_exact=new['answer_index']==gold,
                   wrong_admit=new['status']=='candidate'and new['answer_index']!=gold,
                   dropped_correct=prior['answer_index']==gold and new['answer_index']!=gold)
            by[name]=counts
        stats[seed]=by
    # Exercise intentional conflict instead of relying on a particular frozen
    # network ever choosing the wrong comparator on a synthetic prompt.
    from unittest.mock import patch
    facts='Blue Spruce had 8 items. Blue Spruce had 37 items. Red Elm had 5 items. Red Elm had 11 items.'
    labels='Ridge labels Blue Spruce. Pond labels Red Elm.'
    n=0
    for term,goal in [('greatest',1),('highest',1),('most',1),('smallest',0),('fewest',0),('lowest',0)]:
        msg=facts+' '+labels+' What is the '+term+' recorded count for Ridge?'
        assert check(msg)==[0,1]
        for selected in (0,1):
            fake=dict(status='candidate',answer_index=selected,eligible_indices=[0,1],intent=selected)
            with patch.object(net,'probe',return_value=fake):
                assert (net(msg)['status']=='candidate')==(goal==selected)
                n+=1
    ok=not any(r['dropped_correct']for o in stats.values()for r in o.values())
    atomic(a.out,dict(route='hardened_alias_guard',admitted=ok,polarity_checks=n,before=ref['results'],after=after,stats=stats,
        code=hashlib.sha256(Path('d12a_extreme_safe.py').read_bytes()).hexdigest(),
        note='Direct opt-in candidates only: no fallback on abstention; unsupported controls are synthetic rejections, not language scores. Preserve every historical direct success; no broader generalization implied.'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('pre','out'):p.add_argument('--'+k,type=Path)
    p.add_argument('--threads',type=int);a=p.parse_args();torch.set_num_threads(a.threads);run(a)
