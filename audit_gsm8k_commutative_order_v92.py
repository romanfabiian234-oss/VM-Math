"""Authored operand-order diagnostics, pinned V79 TRAIN only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from audit_gsm8k_joint_reference_v90 import groups
from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH, training_rows


def rank(ref):
    # All story numerals are available before calculation; printed ordinal within raw,
    # chronological producer ordinal within prior references.
    return ref[0]=='step',ref[1]


def majority(counter):
    return counter[True]>=counter[False]


def audit(source=SOURCE_PATH):
    rows=training_rows(source,limit=127,include_division=False)
    episodes=groups(rows)
    where=Counter()
    same=Counter()
    pos=Counter()
    step_op_signature=defaultdict(Counter)
    data=[]
    for fold,ep in episodes:
        for t,depth,width,op,(left,right) in ep:
            if left==right:
                same[op]+=1
                continue
            refs=tuple(sorted((left,right),key=rank))
            report=(left,right)==refs
            kind=tuple(r[0] for r in refs)
            # Numeric values unused. Outcome means the authors' exact orientation.
            key=(op,t,depth,width,refs)
            where[f'{op}:{kind[0]}:{kind[1]}']+=1
            pos[f'{op}:{kind[0]}:{kind[1]}:{str(report).lower()}']+=1
            step_op_signature[key][report]+=1
            data.append((fold,key,report,kind))
    structured=[]
    metrics=defaultdict(Counter)
    for op in '+-*':
        choices=[a for a in data if a[1][0]==op]
        for p,k,seen,kind in choices:
            out=metrics[op]
            mixed=kind[0]!=kind[1]
            out['distinct_rows']+=1
            out['printed_or_older_first']+=seen
            out['printed_or_older_last']+=not seen
            out['mixed_total']+=mixed
            out['mixed_raw_first']+=mixed and seen
            # Whole-doc held CV, same matched-width and family backoff for
            # either operation. Known references/operation is an oracle probe.
            features=lambda k,kind: (k,(k[0],k[1],kind),(k[0],kind),(k[0],))
            banks=defaultdict(Counter)
            for f,j,orientation,local_kind in choices:
                if f!=p:
                    for h in features(j,local_kind):
                        banks[h][orientation]+=1
            keys=features(k,kind)
            tier=next((i for i,h in enumerate(keys) if sum(banks[h].values())>=4),3)
            guess=majority(banks[keys[tier]])
            out[f'majority_tier{tier}_total']+=1
            out['matched_majority_cv_correct']+=guess==seen
    mixed_signatures=sum(c[True]>0 and c[False]>0 for c in step_op_signature.values())
    for k,c in sorted(step_op_signature.items()):
        structured.append((k,c[True],c[False]))
    by_op={}
    for op in '+-*':
        signatures=[c for k,c in step_op_signature.items() if k[0]==op]
        by_op[op]=dict(exact_signatures=len(signatures),
                       mixed_orientation_signatures=sum(min(c[True],c[False])>0 for c in signatures),
                       distinct_refs_in_mixed_signatures=sum(sum(c.values()) for c in signatures if min(c[True],c[False])>0),
                       perfect_in_sample_geometry_majority_hits=sum(max(c[True],c[False]) for c in signatures))
    return dict(scope='pinned_V79_TRAIN_only',numeric_ceiling=127,operations=['+','-','*'],documents=len(rows),
                same_ref_by_operation=same,by_op_and_type_pair=where,by_op_type_pair_orientation=pos,
                authored_order_receipts=metrics,geometry_ambiguity_by_op=by_op,
                mixed_geometry_signatures=mixed_signatures,
                geometry_receipt_sha256=sha256(json.dumps(structured,separators=(',',':'),sort_keys=True).encode()).hexdigest(),
                notice='Oracle unordered references and operation given to order probes. Six folds by entire digit-masked document. Geometry ambiguity measures variation in authored order, not language ambiguity. For +/* alone, swapping two distinct V79 already identified references is exact and safe; subtraction never swapped. No topology or goal changes.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_text(json.dumps(audit(args.source),sort_keys=True,indent=2)+'\n')
