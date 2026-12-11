"""Exact Boolean type masks for admitted unary logic, including bounded mixed ground search."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import product
import json
import math
from pathlib import Path
from statistics import median
from time import process_time_ns
from experiment_queue import atomic
from research_folio_exact_monadic_v563 import args, boolval, independent, parse, polarity, preds, solve
from research_folio_quantifier_source_v562 import VALID, LICENSE, content, facts


class Types:
    def __init__(self, fs):
        ps = sorted(set().union(*(preds(e) for _, _, e in fs)))
        self.index = {p:i for i,p in enumerate(ps)}
        self.full = (1 << (1 << len(ps)))-1
        self.columns = {}
        for p,i in self.index.items():
            width = 1 << i
            # A repeating pattern of width zeroes and width ones.
            self.columns[p] = self.full // ((1 << width)+1) << width
        self.mask = lru_cache(None)(self._mask)
        self.items = tuple(self.compile(item) for item in fs)

    def _mask(self, e):
        op = e[0]
        if op == 'atom':
            return self.columns[e[1]]
        x = self.mask(e[1])
        if op == '¬':
            return self.full ^ x
        y = self.mask(e[2])
        if op == '∧':
            return x & y
        if op == '∨':
            return x | y
        if op == '⊕':
            return x ^ y
        if op == '→':
            return (self.full ^ x) | y
        if op in ('↔','⟷'):
            return self.full ^ x ^ y
        raise ValueError(op)

    def compile(self, item):
        q,_,e = item
        if q:
            return q, None, self.mask(e)
        names = args(e)
        if len(names) == 1:
            return 'single', next(iter(names)), self.mask(e)
        refs = defaultdict(set)
        def visit(f):
            if f[0] == 'atom':
                refs[f[2]].add(f[1])
            else:
                for g in f[1:]:
                    visit(g)
        visit(e)
        return 'mixed', refs, e

    def sat(self, omit):
        live = tuple(f for i,f in enumerate(self.items) if i != omit)
        univ = self.full
        for kind,_,v in live:
            if kind == '∀':
                univ &= v
        if not univ:
            return False
        domains = {}
        mixed = []
        projected = defaultdict(set)
        for kind,name,v in live:
            if kind == '∃' and not (univ & v):
                return False
            if kind == 'single':
                domains[name] = domains.get(name,univ) & v
                if not domains[name]:
                    return False
            if kind == 'mixed':
                mixed.append(v)
                for c,ps in name.items():
                    projected[c].update(ps)
        if not mixed:
            return True
        names = sorted(projected)
        available = []
        for c in names:
            domain = domains.get(c,univ)
            relevant = sum(1 << self.index[p] for p in projected[c])
            signatures = set()
            while domain:
                bit = domain & -domain
                domain ^= bit
                signatures.add((bit.bit_length()-1) & relevant)
            available.append(signatures)
        if math.prod(map(len,available)) > 200000:
            return None
        for row in product(*available):
            assignment = dict(zip(names,row))
            if all(boolval(e,lambda p,c: bool(assignment[c] & (1 << self.index[p]))) for e in mixed):
                return True
        return False

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True);a=p.parse_args()
    path=a.source/'validation.jsonl';content(path,VALID);content(a.source/'LICENSE',LICENSE)
    cases=[];rows=[]
    counts=Counter()
    for r in map(json.loads,path.read_text().splitlines()):
        counts['source_rows']+=1
        if len(r['premises'])!=len(r['premises-FOL']):
            continue
        try:
            fs=tuple(map(parse,r['premises-FOL']));q=parse(r['conclusion-FOL'])
        except ValueError:
            continue
        if len(set().union(*(preds(e) for _,_,e in fs+(q,))))>11:
            counts['over_11_predicates']+=1;continue
        counts['admitted_rows']+=1
        rows.append((facts(r),r['label']))
        for tail in ((),(q,),(polarity(q,True),)):
            cases.append((fs,tail))
    timing=[];stable=None
    for trial in range(3):
        ts=Counter();audit=Counter();full=[]
        for fs,tail in cases:
            combined=fs+tail
            tt=process_time_ns();solver=Types(combined)
            attained=[solver.sat(i if i<len(fs) else -1) for i in range(len(fs)+1)]
            fast=process_time_ns()-tt
            tt=process_time_ns()
            oracle=[independent((fs[:i]+fs[i+1:] if i<len(fs) else fs)+tail) for i in range(len(fs)+1)]
            old=process_time_ns()-tt
            full.append(attained[-1])
            audit['checks']+=len(oracle)
            for i,(x,y) in enumerate(zip(attained,oracle)):
                if x is None:
                    audit['fast_abstain']+=1;continue
                if y is None:
                    audit['grounded_sat_crosschecks']+=1
                    if trial==0:
                        y=solve((fs[:i]+fs[i+1:] if i<len(fs) else fs)+tail)
                else:
                    audit['independent_type_crosschecks']+=1
                assert (y is None and trial>0) or x==y
            if all(x is not None for x in attained+oracle):
                ts['fast_mask_ns']+=fast;ts['independent_ns']+=old;ts['batches']+=1
                if any(k=='mixed' for k,_,_ in solver.items):
                    ts['mixed_batches']+=1
        timing.append(ts)
        if stable is None:
            stable=(full,audit)
        assert stable==(full,audit)
    classifications=Counter();roots=set()
    for (root,expected),(w,x,y) in zip(rows,zip(full[::3],full[1::3],full[2::3])):
        if None in (w,x,y):
            classifications['abstained']+=1;continue
        assert w==(x or y)
        roots.add(root)
        tag='inconsistent_premises' if not w else 'Uncertain' if x and y else 'True' if x else 'False'
        classifications[tag]+=1;classifications['matches_release_label']+=(tag==expected)
    atomic(a.out,dict(route='compiled_boolean_masks_v685',counts=counts,audit=stable[1],
        classifications=classifications,story_roots=len(roots),
        fair_cpu_medians={key:median(v[key] for v in timing) for key in timing[0]},
        performance_scope='Actual compatible FOLIO validation batches, after parsing; mask compilation plus all single-premise deletions and full result; paired CPU comparison excludes batches where either solver abstains.'))
if __name__=='__main__':
    main()
