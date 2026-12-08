"""Matched exposure to new cap-511 V79 TRAIN contexts, never eval."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH, training_rows


def _width(row):
    return len(row['numeric_char_spans'])


def _stratum(row):
    return len(row['path']),row['path'][-1]['op']


class MatchedSampler:
    """Map baseline draw positions to wide positions without changing step/op marginals."""
    def __init__(self, control_rows, wide_rows, seed):
        self.control = tuple(control_rows)
        self.wide = tuple(wide_rows)
        self.seed = seed
        indexed={r['id']:i for i,r in enumerate(self.wide)}
        baseline_ids={r['id'] for r in self.control}
        if len(indexed)!=len(self.wide) or len(baseline_ids)!=len(self.control):
            raise ValueError('duplicate source row IDs')
        self.unchanged=tuple(indexed[r['id']] for r in self.control)
        if any(r!=self.wide[j] for r,j in zip(self.control,self.unchanged,strict=True)):
            raise ValueError('baseline rows are not identical across pools')
        self.novel=defaultdict(list)
        for j,r in enumerate(self.wide):
            if r['id'] not in baseline_ids:
                self.novel[_stratum(r)].append(j)

    def draw(self, control_indices, step=0, substitutions=None):
        ids=tuple(control_indices)
        if not ids or any(type(i) is not int or not 0<=i<len(self.control) for i in ids):
            raise ValueError('invalid baseline draw')
        if substitutions is None:
            substitutions=len(ids)//3
        if type(substitutions) is not int or not 0<=substitutions<=len(ids):
            raise ValueError('invalid substitution count')
        rng=Random(f'vm-v84-wide-matched/{self.seed}/{step}')
        result=[self.unchanged[i] for i in ids]
        receipt=['unchanged']*len(ids)
        order=list(range(len(ids)))
        rng.shuffle(order)
        # Prefer exact inventory size, first without repetition, then permit
        # fresh context repetition after distinct candidates in the batch.
        used=set()
        for same_width,unique in ((True,True),(True,False),(False,True),(False,False)):
            for at in order:
                if not substitutions:
                    return tuple(result),tuple(receipt)
                if receipt[at]!='unchanged':
                    continue
                orig=self.control[ids[at]]
                pool=[j for j in self.novel.get(_stratum(orig),())
                      if (not same_width or _width(self.wide[j])==_width(orig)) and
                      (not unique or j not in used)]
                if pool:
                    j=rng.choice(pool)
                    result[at]=j
                    receipt[at]='exact_width' if _width(self.wide[j])==_width(orig) else 'depth_final_op'
                    used.add(j)
                    substitutions-=1
        return tuple(result),tuple(receipt)


def matched_indices(control_indices,control_rows,wide_rows,seed,step=0,substitutions=None):
    """Convenience interface preserving exact original order, solely wide indices."""
    return MatchedSampler(control_rows,wide_rows,seed).draw(control_indices,step,substitutions)[0]


def audit(source=SOURCE_PATH):
    control=training_rows(source,127,False)
    wide=training_rows(source,511,False)
    out=[]
    for seed in (37,83):
        rng=Random(seed)
        matcher=MatchedSampler(control,wide,seed)
        receipts=Counter()
        coverage=set()
        schedule=[]
        below=0
        for step in range(650):
            ids=[rng.randrange(len(control)) for _ in range(24)]
            indices, labels=matcher.draw(ids,step)
            below+=labels.count('unchanged')!=16
            for i,j,label in zip(ids,indices,labels,strict=True):
                a,b=control[i],wide[j]
                assert _stratum(a)==_stratum(b)
                assert (label=='unchanged')==(a==b)
                if label!='unchanged':
                    assert b['provenance']['max_visible_or_trace']>127
                    coverage.add(b['id'])
                if label=='exact_width':
                    assert _width(a)==_width(b)
            receipts.update(labels)
            schedule.append(indices)
        out.append(dict(seed=seed,draws=sum(receipts.values()),substitution_levels=receipts,
                        distinct_new_contexts=len(coverage),steps_below_eight=below,
                        schedule_sha256=sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()))
    return dict(scope='pinned_V79_TRAIN_controlled_sampler_dry_run_not_fit_telemetry',
                narrow=len(control),wide=len(wide),added=len(wide)-len(control),seeds=out)


if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    args.out.write_text(json.dumps(audit(args.source),sort_keys=True,indent=2)+'\n')
