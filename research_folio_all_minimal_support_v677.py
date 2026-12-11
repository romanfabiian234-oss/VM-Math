"""Complete minimal-support search and annotation rupture under premise deletion."""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from experiment_queue import atomic
from research_folio_quantifier_source_v562 import VALID, LICENSE, content, facts
from research_folio_exact_monadic_v563 import parse, independent, polarity


def minimal_support(n,query):
    visited=set();supports=set()
    todo=[(1<<n)-1]
    while todo:
        mask=todo.pop()
        if mask in visited:
            continue
        visited.add(mask)
        if not query(mask):
            continue
        for i in range(n):
            if mask&(1<<i) and query(mask^(1<<i)):
                mask^=1<<i
        if mask not in supports:
            supports.add(mask)
        todo.extend(m^(1<<i) for m in (v for v in visited if mask&v==mask)
                    for i in range(n) if mask&(1<<i))
    return supports


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    a=p.parse_args()
    content(a.source/'validation.jsonl',VALID);content(a.source/'LICENSE',LICENSE)
    c=Counter();roots=set()
    for line in (a.source/'validation.jsonl').read_text().splitlines():
        r=json.loads(line)
        if len(r['premises'])!=len(r['premises-FOL']) or len(r['premises'])>9 or r['label'] not in ('True','False'):
            continue
        try:
            f=tuple(parse(x) for x in r['premises-FOL']);h=parse(r['conclusion-FOL'])
        except ValueError:
            continue
        n=len(f);full=(1<<n)-1
        t=polarity(h,r['label']=='True'); b=polarity(h,r['label']=='False')
        def rows(m):
            return tuple(z for i,z in enumerate(f) if m&(1<<i))
        @lru_cache(maxsize=None)
        def check(m):
            ans=independent(rows(m)+(t,))
            if ans is None:
                c['subset_limit_hit']+=1
            return ans is False
        if not check(full) or independent(f+(b,)) is not True:
            continue
        # In the complete closure search a deleted member of a certified
        # support must make the full context lose support iff it belongs to
        # every alternative. Enumerate all minimal alternatives to check.
        support=minimal_support(n,check)
        if c['source_rows']<12:
            exhaustive={m for m in range(full+1) if check(m) and
                        not any(check(m^(1<<i)) for i in range(n) if m&(1<<i))}
            assert exhaustive==support
            c['full_subset_crosschecks']+=1
        inter=full
        for m in support: inter&=m
        scoped=[i for i in range(n) if not check(full^(1<<i))]
        assert inter==sum(1<<i for i in scoped)
        c['all_single_deletion_questions']+=n
        c['annotation_becomes_unknown']+=len(scoped)
        c['source_rows']+=1
        c['multiple_minimal_alternatives']+=len(support)>1
        c['min_size']+=min(m.bit_count() for m in support)
        c['support_alternatives_total']+=len(support)
        c['max_alternatives']=max(c['max_alternatives'],len(support))
        roots.add(facts(r))
    assert not c['subset_limit_hit']
    atomic(a.out,dict(route='folio_complete_support_and_deletion',counts=dict(c),story_roots=len(roots)))
if __name__=='__main__':main()
