"""Exact finite-data bounds for one shared decision per observable signature.

Caller supplies an already verified candidate-label envelope. This module
cannot establish what language means or predict out-of-sample performance.
No observations or row labels are included in its aggregate output.
"""
from fractions import Fraction
from itertools import combinations

def _key(x):
    if x is None:return ('none',)
    if type(x) in (str,int,bool):return (type(x).__name__,x)
    if type(x)is tuple:return ('tuple',tuple(_key(v) for v in x))
    raise ValueError('signature must use exact immutable primitive values')

def audit(records,actions):
    if type(actions)is not tuple or not actions or any(type(x)is not str for x in actions) or len(set(actions))!=len(actions):
        raise ValueError('distinct exact action strings required')
    if type(records)is not tuple or not records:raise ValueError('nonempty tuple of records required')
    universe=frozenset(actions);buckets={}
    for row in records:
        if type(row)is not tuple or len(row)!=2:raise ValueError('record arity')
        signature,options=row
        if type(options)is not tuple or not options or any(type(x)is not str for x in options):raise ValueError('nonempty action options')
        acceptable=frozenset(options)
        if not acceptable<=universe:raise ValueError('action outside declared universe')
        buckets.setdefault(_key(signature),[]).append(acceptable)
    correct=safe=disjoint=conflicts=0
    for labels in buckets.values():
        # One shared action, not one independently chosen action per row.
        correct+=max(sum(a in allowed for allowed in labels) for a in actions)
        common=universe.intersection(*labels)
        if common:safe+=len(labels)
        n=sum(not(a&b) for a,b in combinations(labels,2))
        disjoint+=n;conflicts+=int(n>0)
    n=len(records)
    return dict(rows=n,buckets=len(buckets),oracle_correct=correct,oracle_accuracy=str(Fraction(correct,n)),
        zero_conflict_rows=safe,zero_conflict_coverage=str(Fraction(safe,n)),
        pairwise_disjoint_label_pairs=disjoint,buckets_with_disjoint_labels=conflicts)
