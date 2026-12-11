"""Aggregate-only proof support in the pinned FOLIO monadic validation slice."""
import argparse
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import VALID, LICENSE, content, facts
from research_folio_exact_monadic_v563 import parse, independent, solve, polarity


def words(s):
    return set(re.findall(r'[a-z]+',s.lower()))-{'the','a','an','is','are','and','of','to','if','then'}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    content(a.source/'validation.jsonl',VALID);content(a.source/'LICENSE',LICENSE)
    c=Counter()
    roots=set()
    for line in (a.source/'validation.jsonl').read_text().splitlines():
        r=json.loads(line)
        c['scanned']+=1
        if len(r['premises'])!=len(r['premises-FOL']) or len(r['premises'])>9:
            c['unsupported_count']+=1;continue
        if r['label'] not in ('True','False'):
            c['unknown_not_certificate_target']+=1;continue
        try:
            f=tuple(parse(x) for x in r['premises-FOL']); h=parse(r['conclusion-FOL'])
        except ValueError:
            c['unsupported_syntax']+=1;continue
        target=polarity(h,r['label']=='True')
        dual=polarity(h,r['label']=='False')
        n=len(f);full=(1<<n)-1
        def rows(mask):
            return tuple(f[i] for i in range(n) if mask & (1<<i))
        @lru_cache(maxsize=None)
        def sat(mask):
            return independent(rows(mask)+(target,))
        b=independent(f+(dual,))
        if sat(full) is not False or b is not True:
            c['formal_label_mismatch_or_oracle_limit']+=1;continue
        @lru_cache(maxsize=None)
        def entails(mask):
            return sat(mask) is False
        mandatory=[i for i in range(n) if not entails(full^(1<<i))]
        masks=[]
        for order in (range(n),reversed(range(n))):
            m=full
            for i in order:
                trial=m^(1<<i)
                if entails(trial):
                    m=trial
            masks.append(m)
        assert all(entails(m) for m in masks)
        for m in masks:
            assert all(not entails(m^(1<<i)) for i in range(n) if m&(1<<i))
        m=min(masks,key=int.bit_count)
        k=m.bit_count()
        q=words(r['conclusion'])
        ranked=sorted(range(n),key=lambda i:(-len(words(r['premises'][i]) & q),i))
        retrieval=sum(1<<i for i in ranked[:k])
        prefix=(1<<k)-1
        c['same_k_overlap_entails']+=entails(retrieval)
        c['same_k_prefix_entails']+=entails(prefix)
        c['greedy_repaired_entails']+=1
        c['greedy_smaller_than_full']+=k<n
        c['greedy_differs_by_order']+=masks[0]!=masks[1]
        c['different_greedy_sizes']+=masks[0].bit_count()!=masks[1].bit_count()
        c['individually_nonessential_present_in_certificate']+=len(mandatory)<k
        c['full_premises']+=n;c['best_greedy_premises']+=k
        c['unsupported_subset_oracles']+=sum(sat(i) is None for i in (retrieval,prefix))
        if c['greedy_repaired_entails']<=18:
            for mm in (full,m,retrieval,prefix):
                if sat(mm) is not None:
                    assert solve(rows(mm)+(target,))==sat(mm)
                    c['sympy_grounded_crosschecks']+=1
        roots.add(facts(r))
    atomic(a.out,dict(route='folio_minimal_formal_proof_support',counts=dict(c),story_roots=len(roots),
       scope='Author validation only, supported exact monadic formulas and consistent True/False labels; subset-minimal greedy, not minimum cardinality; lexical test given same support size, no model fitting.'))
if __name__=='__main__':main()
