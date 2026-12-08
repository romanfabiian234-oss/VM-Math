"""V79 TRAIN-only dependency-type prevalence and document-blocked probes."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH, training_rows


def majority_counts(rows, mode):
    groups=defaultdict(Counter)
    for t,depth,op,pair in rows:
        key=mode(t,depth,op)
        for side,kind in enumerate(pair):
            groups[(key,side)][kind]+=1
            if key != ():
                groups[((),side)][kind]+=1
    return groups


def audit(source=SOURCE_PATH):
    episodes=training_rows(source=source,limit=127,include_division=False)
    folds=defaultdict(list)
    prevalence=Counter()
    bins=Counter()
    # Normalized exact document fingerprint blocks duplicates (literal values replaced);
    # approximate paraphrases are not guaranteed disjoint.
    groups=set()
    for e in episodes:
        norm=' '.join(re.findall(r'[a-z]+|<n>',re.sub(r'[0-9]+','<n>',e['prompt'].lower())))
        digest=sha256(norm.encode()).digest()
        fold=int.from_bytes(digest[:8],'big')%6
        groups.add(digest)
        steps=[]
        for t,n in enumerate(e['path']):
            pair=tuple(n[k][0] for k in ('left','right'))
            depth=len(e['path'])
            steps.append((t,depth,n['op'],pair))
            bins[f'{t+1}/{depth}/{n["op"]}/{"/".join(pair)}']+=1
            for side,kind in zip(('left','right'),pair,strict=True):
                prevalence[f'{side}/{kind}']+=1
        folds[fold].append(steps)

    modes={
        'always_raw':None,
        'global_left_right':lambda t,d,o:(),
        'position_only':lambda t,d,o:t,
        'position_plus_gold_depth_op_upper_probe':lambda t,d,o:(t,d,o),
    }
    def best(freq):
        return min(('raw','step'),key=lambda kind:(-freq[kind],kind))
    results={}
    for name,mode in modes.items():
        counts=Counter()
        for fold,ev in folds.items():
            fr=majority_counts((x for f,eps in folds.items() if f!=fold for ep in eps for x in ep),mode) if mode else {}
            for episode in ev:
                perfect=True
                for t,d,o,truth in episode:
                    g=tuple(best(fr.get((mode(t,d,o),j)) or fr[((),j)]) if mode else 'raw' for j in (0,1))
                    counts['operand_total']+=2
                    counts['steps_total']+=1
                    counts['steps_both_correct']+=g==truth
                    perfect &= g==truth
                    for j in (0,1):
                        counts['operands_correct']+=g[j]==truth[j]
                        counts[f'{truth[j]}_total']+=1
                        counts[f'{truth[j]}_correct']+=g[j]==truth[j]
                counts['documents_all_steps_correct']+=perfect
                counts['documents_total']+=1
        results[name]=dict(counts)
    return dict(scope='pinned_V79_TRAIN_only',documents=len(episodes),normalized_document_groups=len(groups),
                folds={i:len(eps) for i,eps in sorted(folds.items())},prevalence=prevalence,
                steps_by_position_depth_operator_and_roles=bins,whole_document_blocked=results)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.source),sort_keys=True,indent=2)+'\n')
