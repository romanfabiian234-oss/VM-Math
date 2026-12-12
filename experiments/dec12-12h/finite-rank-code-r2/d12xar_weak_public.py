"""Additional public TRAIN-only screens for numeric identifiability.

Use python d12xar_weak_public.py --train train.jsonl. Requires the same
local source layout as d12xar_train_public.py --stage chart-check.
No text, source answers, private labels or held data returned.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import json,argparse,re
import d12xar_single_display as Single
import d12xar_weak_audit as Q

def strict(B,s):
    try:old=B.B.parse_extended(s)
    except ValueError:return 'original_reject'
    try:_,clean=B.normalize(s)
    except ValueError as e:return 'strict_reject:'+str(e)
    if old!=clean:raise ValueError('quantity or token drift')
    return 'exact_match'
def audit(src):
    U=Q.V.modules().U
    full=Counter();leading=Counter()
    for item in U.B.raw(src,'train'):
        prompt=item['question'];gate=strict(U,prompt)
        full[gate]+=1
        if re.search(r'(?<![0-9])\.[0-9]',prompt):leading[gate]+=1
    result=Q.summary(src);single=Single.run(src)
    return dict(route='upstream_answer_audit',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        train=full,leading=leading,answer=result,expression=single,
        scope=['Three distinct strictly positive numbers for answer audit; reserve untouched. No test or fit.',
            'Only 80 eligible one-display candidates entered the narrow AST gate. No admitted row.',
            'One diagnostic function means unique within 80 exact signed three-input formulas at specific observed values. It is not a semantic acceptance rule.',
            'Digit- and family-matched shuffled targets are sampled with replacement, not independent cases. The control excludes strata with no alternative.',
            'The earlier raw reader admits some leading-dot strings that the pre-existing strict frontend declines. Those exclusions need not all be malformed data.'])
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--train',type=Path,required=True);p.add_argument('--threads',type=int,default=1)
    p.add_argument('--out',type=Path)
    a=p.parse_args();record=audit(a.train)
    if a.out:
        with a.out.open('x')as f:json.dump(record,f,sort_keys=True,indent=2)
    else:print(json.dumps(record,sort_keys=True,indent=2))
if __name__=='__main__':main()
