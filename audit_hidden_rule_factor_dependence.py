"""Generated TRAIN/dev-only dependence audit for hidden program factor labels.

Statistics use the uniform distribution over exact supported *syntactic*
triples. No held fixture or model weights are read. A cross-product error
means a grammar-valid triple unsupported by demonstrations, not a scorer error.
"""
import argparse
from collections import Counter, defaultdict
import json
from math import log2
from pathlib import Path
from time import perf_counter, process_time

from vm_hidden_rule_induction_data import development_rows, training_rows
from vm_hidden_rule_program_data import support


def _fingerprint(demos):
    return tuple(sorted((tuple(x), y) for x,y in demos))


def _entropy(rows):
    counts=Counter(rows)
    n=sum(counts.values())
    return log2(n)-sum(k*log2(k) for k in counts.values())/n


def _detail(factors):
    gset={g for g,l,r in factors}
    if len(gset)<2:
        return None
    lset={l for g,l,r in factors}
    rset={r for g,l,r in factors}
    independent=len(gset)*(len(lset)*len(rset)-len(lset&rset))
    scoped=defaultdict(lambda:(set(),set()))
    for g,l,r in factors:
        ls,rs=scoped[g]
        ls.add(l);rs.add(r)
    conditioned=sum(len(ls)*len(rs)-len(ls&rs) for ls,rs in scoped.values())
    n=len(factors)
    assert n<=conditioned<=independent
    hg=_entropy(g for g,l,r in factors)
    hl=_entropy(l for g,l,r in factors)
    hr=_entropy(r for g,l,r in factors)
    h_gl=_entropy((g,l) for g,l,r in factors)
    h_gr=_entropy((g,r) for g,l,r in factors)
    h_lr=_entropy((l,r) for g,l,r in factors)
    h_glr=_entropy(factors)
    return dict(support=n,guards=len(gset),independent=independent,conditioned=conditioned,
        independent_unsupported=independent-n,conditioned_unsupported=conditioned-n,
        guard_left_mi_bits=max(0,hg+hl-h_gl),guard_right_mi_bits=max(0,hg+hr-h_gr),
        guard_arm_pair_mi_bits=max(0,hg+h_lr-h_glr),
        left_right_conditional_mi_bits=max(0,h_gl+h_gr-hg-h_glr))


def _summary(records):
    d=[x for x in records if x is not None]
    n=len(d)
    cols=('support','guards','independent','conditioned','independent_unsupported','conditioned_unsupported')
    out=dict(rows=len(records),multi_guard=n,
             guard_conditioning_reduces=sum(x['conditioned']<x['independent'] for x in d),
             independent_has_unsupported=sum(x['independent_unsupported']>0 for x in d),
             conditioned_has_unsupported=sum(x['conditioned_unsupported']>0 for x in d))
    if n:
        for k in cols:
            out[k+'_sum']=sum(x[k] for x in d)
        for k in ('guard_left_mi_bits','guard_right_mi_bits','guard_arm_pair_mi_bits',
                  'left_right_conditional_mi_bits'):
            out['mean_'+k]=sum(x[k] for x in d)/n
        out['independent_unsupported_fraction']=out['independent_unsupported_sum']/out['independent_sum']
        out['conditioned_unsupported_fraction']=out['conditioned_unsupported_sum']/out['conditioned_sum']
        out['unsupported_removed_fraction']=1-out['conditioned_unsupported_sum']/max(1,out['independent_unsupported_sum'])
    return out


def panel(rows):
    before_cpu=process_time();before_wall=perf_counter()
    cache={}
    by_status=defaultdict(list)
    siblings=defaultdict(list)
    support_sizes=Counter()
    guards_sizes=Counter()
    all_details=[]
    for r in rows:
        k=_fingerprint(r['demos'])
        if k not in cache:
            s=support(r['demos'])
            cache[k]=(s,_detail(s))
        s,d=cache[k]
        assert bool(s)==(r['status']!='contradictory')
        support_sizes[len(s)]+=1
        guards_sizes[len({g for g,_,_ in s})]+=1
        all_details.append(d)
        by_status[r['status']].append(d)
        siblings[r['parent']].append((r,k,s))
    pairs=Counter()
    for a,b in siblings.values():
        ra,ka,sa=a; rb,kb,sb=b
        f=ra['family']
        assert f==rb['family']
        if ka==kb:
            pairs['same_evidence_distinct_query']+=1
            assert ra['query']!=rb['query'] and sa==sb
            pairs['same_evidence_identical_support']+=1
            if ra['status']!=rb['status']:
                pairs['same_evidence_different_status']+=1
            elif ra['answer']!=rb['answer']:
                pairs['same_evidence_different_answers']+=1
        elif f=='one_evidence_flip':
            assert ra['query']==rb['query'] and sa and sb and set(sa).isdisjoint(sb)
            pairs['changed_evidence_disjoint_support']+=1
        elif f=='conflict_evidence':
            assert ra['query']==rb['query'] and bool(sa)!=bool(sb)
            pairs['changed_evidence_eliminated_support']+=1
        else:
            raise AssertionError(f)
    return dict(rows=len(rows),parents=len(siblings),evidence_cache_entries=len(cache),
        metrics=_summary(all_details),by_status={s:_summary(v) for s,v in sorted(by_status.items())},
        distinct_evidence_metrics=_summary([d for s,d in cache.values()]),
        support_sizes=dict(sorted(support_sizes.items())),guard_counts=dict(sorted(guards_sizes.items())),
        paired_invariance=dict(pairs),cpu_seconds=process_time()-before_cpu,
        wall_seconds=perf_counter()-before_wall)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-parents',type=int,default=256)
    p.add_argument('--dev-parents',type=int,default=32)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    before_cpu=process_time();before_wall=perf_counter()
    out={}
    for seed in (37,83):
        out[f'train-{seed}']=panel(training_rows(seed,a.train_parents))
    for seed in (937,983):
        out[f'dev-{seed}']=panel(development_rows(seed,a.dev_parents))
    report=dict(panels=out,total_cpu_seconds=process_time()-before_cpu,
                total_wall_seconds=perf_counter()-before_wall)
    s=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if a.out is None:
        print(s,end='')
    else:
        a.out.write_text(s)


if __name__=='__main__':
    main()
