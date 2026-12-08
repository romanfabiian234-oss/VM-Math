"""Reserved DEV-only sign calibration cohort, with optional balanced event audit.

All rows preserve their source text and annotations verbatim; the optional
event roster is separate and must not be mistaken for natural prevalence.
No model scoring, threshold fitting, training or test inputs are done here.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

import vm_transfer_signed_exchange_data as exchange

CALIBRATION_SEED_OFFSET=26_170_000
REFERENCE_DEV_SEEDS=(937,983)
REFERENCE_DEV_PARENTS=32


def _digest(obj):
    return sha256(json.dumps(obj,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def _validate(rows):
    grouped=defaultdict(list)
    for r in rows:
        grouped[r['parent']].append(r)
        if r['plan'] is None:
            assert r['status']=='unknown' and r['answer'] is None
            continue
        assert r['status']=='unique'
        digits=list(map(int,re.findall(r'[0-9]+',r['text'])))
        i,s,j,t,k=r['plan']
        assert len({i,j,k})==3 and all(0<=a<len(digits) for a in (i,j,k))
        assert s in (-1,0,1) and t in (-1,0,1)
        assert digits[i]+s*digits[j]+t*digits[k]==r['answer']
    assert all(len(group)==2 for group in grouped.values())
    assert len({r['id'] for r in rows})==len(rows)==len({r['text'] for r in rows})


def calibration_rows(seed,parents=128):
    """Return 2*parents original development rows at a reserved positive offset."""
    if type(seed) is not int or not 0<=seed<1_000_000:
        raise ValueError('seed must be a nonnegative experiment seed below one million')
    if type(parents) is not int or not 4<=parents<=256:
        raise ValueError('calibration parents must be an integer in 4..256')
    rows=exchange.development_rows(CALIBRATION_SEED_OFFSET+seed,parents)
    _validate(rows)
    return rows


def stratified_event_indices(rows,seed):
    """Deterministic sign-balanced audit focusing equally on either chronological slot.

    Each output tuple is (raw row index, event slot). This subsampled roster is
    optional and changes class priors: do not use it as a hidden fitting filter.
    """
    grouped=defaultdict(list)
    for i,row in enumerate(rows):
        if row['plan'] is not None:
            for slot,sign in enumerate(row['plan'][1::2]):
                grouped[(slot,sign)].append((i,slot))
    rng=Random(f'vm-transfer-sign-calibration-diagnostic/v1/{seed}')
    result=[]
    for slot in range(2):
        n=min(len(grouped[(slot,s)]) for s in (-1,0,1))
        for sign in (-1,0,1):
            result.extend(rng.sample(grouped[(slot,sign)],n))
    return sorted(result)


def calibration_data(seed,parents=128):
    """Return (unchanged rows, aggregate provenance/coverage, no raw exports)."""
    rows=calibration_rows(seed,parents)
    by_slot=[Counter(r['plan'][1+2*i] for r in rows if r['plan'] is not None) for i in range(2)]
    ref_overlap={}
    # Only previously generated development cohorts; never a held/test fixture.
    text_set={r['text'] for r in rows}
    for k in REFERENCE_DEV_SEEDS:
        ref=exchange.development_rows(k,REFERENCE_DEV_PARENTS)
        ref_overlap[str(k)]=len(text_set & {r['text'] for r in ref})
    if any(ref_overlap.values()):
        raise ValueError('calibration text collides exactly with ordinary DEV; not independent as keyed')
    sampled=stratified_event_indices(rows,seed)
    summary={
        'requested_seed':seed,'source_seed':CALIBRATION_SEED_OFFSET+seed,
        'source_split':'development','parents':parents,'rows':len(rows),
        'status':dict(Counter(r['status'] for r in rows)),
        'chronological_event_signs':[{str(k):v for k,v in sorted(c.items())} for c in by_slot],
        'family_counts':dict(Counter(r['family'] for r in rows)),
        'rows_sha256':_digest(rows),'texts_sha256':_digest([r['text'] for r in rows]),
        'generator_sha256':sha256(Path(exchange.__file__).read_bytes()).hexdigest(),
        'reference_dev_exact_text_overlaps':ref_overlap,
        'sign_balanced_diagnostic_only':{
            'events':len(sampled),
            'by_slot_sign':{str((slot,sign)):sum(j==slot and rows[i]['plan'][1+2*j]==sign for i,j in sampled)
                           for slot in range(2) for sign in (-1,0,1)},
            'roster_sha256':_digest(sampled),
        },
        'caveat':'Shared development templates; seed/exact-text separation is not independent human provenance.',
    }
    return rows,summary
