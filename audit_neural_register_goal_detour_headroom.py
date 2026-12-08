"""Lightweight diagnostic on synthetic register-goal TRAIN only.

4/5-step generator rows are repurposed here as long training-design data,
not as held performance. No model, checkpoints, serialized fixtures, or fits.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json

from vm_register_goal_training import development_rows, teach_states, training_rows


def _write(state, instruction):
    op,dst,l,r=instruction
    assert op in ('+','-')
    n=state[l]+state[r] if op=='+' else state[l]-state[r]
    if not -2048 <= n <= 2047:
        return None
    return state[:dst]+(n,)+state[dst+1:]


def analyze(row):
    menu,goal=row['menu'],row['goal']
    initial=tuple(row['initial'])
    table={tuple(x['state']):x for x in row['teaching']}
    start=table[initial]
    optimal=set(start['actions'])
    assert optimal==set(row['optimal_actions'])

    def dist(x):
        return sum(abs(x[j]-v) for j,v in goal)

    gains={}
    base=dist(initial)
    for i,ins in enumerate(menu):
        target=_write(initial,ins)
        if target is not None:
            gains[i]=base-dist(target)
    best_opt=max(gains[i] for i in optimal)
    best_alt=max((g for i,g in gains.items() if i not in optimal),default=None)
    alt_ge=best_alt is not None and best_alt>=best_opt
    distractor=alt_ge and best_alt>0
    strict_distractor=distractor and best_alt>best_opt

    @lru_cache(None)
    def path_shapes(state, used):
        rec=table[state]
        if rec['remaining']==0:
            assert dist(state)==0
            return frozenset({(0,0,0,0)})
        shapes=set()
        for i,child in zip(rec['actions'],rec['next_states'],strict=True):
            target=tuple(child)
            assert _write(state,menu[i])==target and table[target]['remaining']==rec['remaining']-1
            bit=1<<menu[i][1]
            delta=dist(target)-dist(state)
            for rises,flat,ascent,repeats in path_shapes(target,used|bit):
                shapes.add((rises+int(delta>0),flat+int(delta==0),
                            ascent+max(delta,0),repeats+int(bool(used&bit))))
        return frozenset(shapes)

    paths=path_shapes(initial,0)
    min_rises=min(x[0] for x in paths)
    max_rises=max(x[0] for x in paths)
    min_repeat=min(x[3] for x in paths)
    max_repeat=max(x[3] for x in paths)

    return dict(cap=row['cap'], targets=len(goal),
        repeat_class='all' if min_repeat else 'some' if max_repeat else 'none',
        root_all_opt_worse=int(best_opt<0),root_no_opt_improves=int(best_opt<=0),
        root_any_alt_ge_best=int(alt_ge),root_earned_decoy_ties_or_beats=int(distractor),
        root_earned_decoy_strict=int(strict_distractor),
        root_all_greedy_opt=int(not alt_ge),
        forced_l1_rise_anywhere=int(min_rises>0),optional_l1_rise=int(min_rises==0<max_rises),
        forced_plateau_anywhere=int(min(x[1] for x in paths)>0),
        min_rises=min_rises,max_rises=max_rises,
        min_ascent_l1=min(x[2] for x in paths),
        min_repeated_writes=min_repeat,max_repeated_writes=max_repeat,
        all_paths_nonrepeat=int(max_repeat==0),
        best_opt_gain=best_opt,best_nonopt_gain=best_alt,
        hard=int(best_opt<0 or strict_distractor),easy=int(not alt_ge and best_opt>0))


_KEYS=('root_all_opt_worse','root_no_opt_improves','root_any_alt_ge_best',
       'root_earned_decoy_ties_or_beats','root_earned_decoy_strict','root_all_greedy_opt',
       'forced_l1_rise_anywhere','optional_l1_rise','forced_plateau_anywhere',
       'min_rises','max_rises','min_ascent_l1','min_repeated_writes','max_repeated_writes')


def _stats(items):
    sm=Counter()
    for x in items:
        sm.update({k:x[k] for k in _KEYS})
    out=dict(n=len(items),**sm)
    out['repeat_class']=dict(Counter(x['repeat_class'] for x in items))
    out['max_min_ascent_l1']=max((x['min_ascent_l1'] for x in items),default=0)
    out['max_min_rises']=max((x['min_rises'] for x in items),default=0)
    return out


def panel(rows, repurposed_long):
    grouped=defaultdict(list)
    by_depth=defaultdict(list)
    by_repeat=defaultdict(list)
    by_depth_target_repeat=defaultdict(list)
    qa={}
    for i,r in enumerate(rows):
        # Recompute teaching for each initial family before using cached labels.
        if i<8:
            assert teach_states(r)==r['teaching']
        stat=analyze(r)
        grouped[r['parent']].append(stat)
        by_depth[(stat['cap'],stat['targets'])].append(stat)
        by_repeat[stat['repeat_class']].append(stat)
        by_depth_target_repeat[(stat['cap'],stat['targets'],stat['repeat_class'])].append(stat)
        qa[r['id']]=stat

    matched=Counter()
    for pair in grouped.values():
        a,b=pair
        assert a['cap']==b['cap']
        if (a['hard'] and b['easy']) or (b['hard'] and a['easy']):
            matched[(a['cap'],'same_source')]+=1
            if a['targets']==b['targets']:
                matched[(a['cap'],'same_source_and_target_count')]+=1
                if a['repeat_class']==b['repeat_class']:
                    matched[(a['cap'],'same_source_target_count_repetition')]+=1

    fmt=lambda groups:{'/'.join(map(str,k)):_stats(v) for k,v in sorted(groups.items())}
    parent_strata=defaultdict(Counter)
    # A parent contributes at most one eligible row to each stratum/class.
    # This is an upper bound on independent matched samples across parents.
    for pair in grouped.values():
        seen=set()
        for z in pair:
            cell=(z['cap'],z['targets'],z['repeat_class'])
            if z['hard']:seen.add((cell,'hard'))
            if z['easy']:seen.add((cell,'easy'))
        for cell,key in seen:
            parent_strata[cell][key]+=1
    upper={ '/'.join(map(str,k)):min(v['hard'],v['easy']) for k,v in sorted(parent_strata.items()) }
    return dict(repurposed_long_for_train=repurposed_long,parents=len(grouped),overall=_stats(list(qa.values())),
                depth_target=fmt(by_depth),repeat={k:_stats(v) for k,v in sorted(by_repeat.items())},
                depth_target_repeat=fmt(by_depth_target_repeat),
                within_parent_matched={f'{d}/{c}':v for (d,c),v in sorted(matched.items())},
                across_parent_stratified_pair_upper_bound=upper)


def main():
    from pathlib import Path
    from time import process_time
    started=process_time()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--short-parents',type=int,default=128)
    p.add_argument('--long-parents',type=int,default=128)
    p.add_argument('--out',type=Path)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    arg=p.parse_args()
    report={}
    for seed in (37,83):
        report[f'short-{seed}']=panel(training_rows(seed,arg.short_parents),False)
    for seed in (9037,9083):
        report[f'long-repurposed-{seed}']=panel(development_rows(seed,arg.long_parents),True)
    z=dict(results=report,gate=True,cpu_seconds=process_time()-started)
    if arg.out is not None:
        arg.out.parent.mkdir(parents=True,exist_ok=True)
        partial=arg.out.with_suffix(".tmp")
        partial.write_text(json.dumps(z,indent=2,sort_keys=True)+"\n")
        partial.replace(arg.out)
    else:
        print(json.dumps(z,indent=2,sort_keys=True))


if __name__=='__main__':
    main()
