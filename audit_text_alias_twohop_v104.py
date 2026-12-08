"""Training-only whole-body fold scalar probes for V104 generic bridge features."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from struct import pack,unpack

from audit_text_group_lexical_v102 import load_functions,_cv
from vm_text_digit_alias_bridges_v103 import batch


def audit(seed,steps,batch_size):
    shared,shared_hash=load_functions('neural_text_group_lexical_v102.py',{'_sets'},{'BOUNDARY'})
    v104,feature_hash=load_functions('neural_text_alias_twohop_v104.py',{'_clauses','_per_number'},{'FEATURES'})
    v104.update(shared,math=math,Counter=Counter)
    tf,tokenizer_hash=load_functions('neural_transfer_story.py',{'tokenize'},{'TOKEN','DIGIT','MAX_TOKENS','MAX_NUMBERS'})
    data={mode:{arm:[] for arm in ('active','control')} for mode in ('alias','direct')}
    receipts={mode:Counter() for mode in data}
    names=v104['FEATURES']
    raw_sha=sha256()
    for step in range(1,steps+1):
        rows=batch(seed,step,batch_size,'active')
        raw_sha.update(json.dumps(rows,separators=(',',':'),sort_keys=True).encode())
        for a,b in zip(rows[::2],rows[1::2],strict=True):
            mode='alias' if a['query_uses_alias'] else 'direct'
            assert a['query_uses_alias']==b['query_uses_alias']
            arms={arm:[] for arm in ('active','control')}
            shifts=[]; seen_bodies=[]
            for row in (a,b):
                tokens,nums,_,q0,_=tf['tokenize'](row['prompt'])
                assert [int(tokens[i]) for i in nums]==row['values']
                body=tokens[:q0]
                seen_bodies.append(body)
                key='\x1f'.join(body).encode()
                shift=1+int.from_bytes(sha256(b'v104-twohop-rotation\0'+key).digest()[:8],'big')%(len(nums)-1)
                fold_key=' '.join('<n>' if w.isdigit() else w for w in body)
                fold=int.from_bytes(sha256(fold_key.encode()).digest()[:8],'big')%6
                shifts.append((shift,fold))
                vectors=[tuple(unpack('f',pack('f',x))[0] for x in features)
                         for features in v104['_per_number'](tokens,nums,q0)]
                perm=vectors[shift:]+vectors[:shift]
                if Counter(vectors)!=Counter(perm):
                    raise ValueError('control rotation altered feature multiset')
                s=receipts[mode]
                s['rows']+=1;s['slots']+=len(vectors)
                s['changed_feature_slots']+=sum(x!=y for x,y in zip(vectors,perm,strict=True))
                s['same_feature_vector_any_other_slot']+=sum(n for n in Counter(vectors).values() if n>1)
                s['rows_with_nonzero_aligned_features']+=any(any(v) for v in vectors)
                s['rows_with_any_unique_gold_feature_vector']+=any(
                    v not in {r for r,m in zip(vectors,row['eligible'],strict=True) if not m}
                    for v,m in zip(vectors,row['eligible'],strict=True) if m)
                mask=tuple(row['eligible'])
                arms['active'].append((tuple(zip(*vectors)),mask))
                arms['control'].append((tuple(zip(*perm)),mask))
            if shifts[0]!=shifts[1] or seen_bodies[0]!=seen_bodies[1]:
                raise ValueError('twin split/body/control host changed')
            for arm,twins in arms.items():
                data[mode][arm].append((shifts[0][1],twins))
    return dict(seed=seed,steps=steps,batch_size=batch_size,feature_availability=receipts,
                source_active_sha256=raw_sha.hexdigest(),
                v104_arch_sha256=feature_hash,v102_word_feature_sha256=shared_hash,tokenizer_sha256=tokenizer_hash,
                methods={mode:{arm:{name:_cv(r,j) for j,name in enumerate(names)}
                               for arm,r in d.items()} for mode,d in data.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=180)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 12<=a.steps<=600:raise ValueError('invalid finite audit horizon')
    a.out.write_text(json.dumps(dict(scope='V103 synthetic TRAIN only; exact V104 raw extractor, identity-vs-body-hash rotation; six normalized complete-body folds per group, other-fold exact-mask scalar threshold; not neural performance',seeds=[audit(s,a.steps,a.batch) for s in (37,83)]),indent=2,sort_keys=True)+'\n')
