"""Known-operation pair-rank feasibility, pinned GSM8K TRAIN only.

An accidental exact-intermediate collision is unlabelled, not a positive
or a negative. Arithmetic here is offline label verification only.
"""
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from operator import add, mul, sub

import vm_authentic_pair_op_data_v41 as base

SOURCE_PATH=base.SOURCE_PATH
OPS={'+':add,'-':sub,'*':mul}


def _positions(row):
    physical=base._physical(row['text'])
    assert 2<=len(physical)<=16
    assert [n for n,_,_,_ in physical]==row['numeric_token_indices']
    assert [[p,q] for _,p,q,_ in physical]==row['numeric_char_spans']
    for _,a,b,v in physical:
        piece=row['text'][a:b]
        assert piece.isascii() and piece.isdigit() and int(piece)==v
    return physical


def _valid_exact_pair(pair,n):
    return (isinstance(pair,(list,tuple)) and len(pair)==2
            and all(type(i) is int and 0<=i<n for i in pair)
            and pair[0]!=pair[1])


def classify_pair(pair,row):
    """Classify exact ordinal pointers; malformed or approximate input is rejected."""
    physical=_positions(row)
    if not _valid_exact_pair(pair,len(physical)):
        raise ValueError('candidate must contain two exact distinct physical numeral ordinals')
    values=[v for _,_,_,v in physical]
    op=row['operator']; expected=row['observed_step_result']
    i,j=pair
    positive=list(pair) in row['pair_targets']
    hit=OPS[op](values[i],values[j])==expected
    if positive:
        assert hit
        return 'positive'
    return 'ambiguous_equal' if hit else 'negative'


def training_rows(source=SOURCE_PATH,limit=127):
    """Return original V41 rows plus private three-way exact candidate labels."""
    result=[]
    for row in base.training_rows(source=source,limit=limit):
        phys=_positions(row); n=len(phys)
        actual=tuple(row['ordered_operands']); op=row['operator']
        vals=[v for _,_,_,v in phys]
        assert _valid_exact_pair(actual,n)
        assert vals[actual[0]]!=vals[actual[1]]
        verified=row['observed_step_result']
        assert OPS[op](*[vals[i] for i in actual])==verified
        expected={actual} if op=='-' else {actual,actual[::-1]}
        assert {tuple(p) for p in row['pair_targets']}==expected
        target={'positive_pairs':[],'negative_pairs':[],'ambiguous_equal_pairs':[]}
        for a,b in permutations(range(n),2):
            candidate=(a,b)
            hit=OPS[op](vals[a],vals[b])==verified
            if candidate in expected:
                assert hit
                category='positive_pairs'
            elif hit:
                category='ambiguous_equal_pairs'
            else:
                category='negative_pairs'
            target[category].append([a,b])
        assert sum(map(len,target.values()))==n*(n-1)
        assert all(OPS[op](vals[a],vals[b])!=verified for a,b in target['negative_pairs'])
        assert all(OPS[op](vals[a],vals[b])==verified for a,b in target['ambiguous_equal_pairs'])
        assert not any(tuple(p) in expected for p in target['ambiguous_equal_pairs'])
        result.append(dict(row,**target))
    return result


def audit_source(source=SOURCE_PATH,limit=127):
    rows=training_rows(source=source,limit=limit)
    ops={op:Counter() for op in OPS}
    for r in rows:
        c=ops[r['operator']]
        c['anchors']+=1
        actual=tuple(r['ordered_operands'])
        c['physical_first_operand_after_second']+=actual[0]>actual[1]
        c['physical_first_operand_before_second']+=actual[0]<actual[1]
        pos,neg,amb=(r[k] for k in ('positive_pairs','negative_pairs','ambiguous_equal_pairs'))
        c['positive_pairs']+=len(pos)
        c['negative_pairs']+=len(neg)
        c['ambiguous_equal_pairs_withheld']+=len(amb)
        c['rows_with_any_definite_negative']+=bool(neg)
        c['rows_with_changed_operand_identity_negative']+=any(set(p)!=set(actual) for p in neg)
        c['rows_with_ambiguous_equal_pair']+=bool(amb)
    total=Counter()
    for c in ops.values():
        total.update(c)
    canonical=json.dumps([(r['id'],r['positive_pairs'],r['negative_pairs'],r['ambiguous_equal_pairs'])
                          for r in rows],separators=(',',':')).encode()
    return {
        'split':'train','source_sha256':base.SOURCE_SHA256,'source_commit':base.SOURCE_COMMIT,
        'limit':limit,'rows':len(rows),'operators':{k:dict(c) for k,c in ops.items()},
        'total':dict(total),
        'fraction_any_negative':total['rows_with_any_definite_negative']/len(rows) if rows else None,
        'fraction_changed_member_negative':total['rows_with_changed_operand_identity_negative']/len(rows) if rows else None,
        'target_sha256':sha256(canonical).hexdigest(),
        'scope':'annotated first intermediate only; no final labels, TEST, held or raw publication',
        'false_negative_guard':'A candidate is negative only when exact integer expected-operation output differs '
                               'from the verified intermediate. Equal-result non-anchors are withheld, not promoted.',
    }
