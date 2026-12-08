"""V102 TRAIN-only, frozen lexical feature threshold sanity check, no Torch."""
import argparse
import ast
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from itertools import accumulate
import json
from pathlib import Path
import re
from struct import pack, unpack

from vm_text_digit_group_twins_v101 import MARKER, batch

ROOT=Path(__file__).parent


def load_functions(name, functions, constants):
    blob=(ROOT/name).read_bytes()
    module=ast.parse(blob)
    nodes=[n for n in module.body
           if (isinstance(n,ast.FunctionDef) and n.name in functions)
           or (isinstance(n,ast.Assign) and len(n.targets)==1
               and isinstance(n.targets[0],ast.Name) and n.targets[0].id in constants)]
    if len(nodes)!=len(functions)+len(constants):
        raise ValueError('upstream lexical API version drift')
    env={'re':re}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),name,'exec'),env)
    return env,sha256(blob).hexdigest()


def _datum(features,mask):
    pos=[x for x,g in zip(features,mask,strict=True) if g]
    neg=[x for x,g in zip(features,mask,strict=True) if not g]
    if not pos or not neg:raise ValueError('need mask with positive and negative')
    return features,mask,min(pos),max(neg)


def _best(train, grid):
    # shared loop computes exact whole-episode and individual candidate
    # correctness counts for all thresholds without re-running features.
    m=len(grid)
    entire=[0]*(m+1); slots=[0]*(m+1)
    for f,g,minpos,maxneg in train:
        lo,hi=bisect_right(grid,maxneg),bisect_right(grid,minpos)
        if lo<hi:
            entire[lo]+=1; entire[hi]-=1
        for x,y in zip(f,g,strict=True):
            k=bisect_right(grid,x)
            if y:slots[0]+=1;slots[k]-=1
            else:slots[k]+=1;slots[m]-=1
    whole=list(accumulate(entire)); correct=list(accumulate(slots))
    i=max(range(m),key=lambda i:(whole[i],correct[i],-i))
    return grid[i]


def _cv(rows,column):
    by_fold={k:[] for k in range(6)}
    for fold, twins in rows:
        by_fold[fold].append([_datum(f[column],g) for f,g in twins])
    total=Counter(); thresholds=[]
    for k,test in by_fold.items():
        train=[r for j,t in by_fold.items() if j!=k for twin in t for r in twin]
        # Both the threshold and its grid strictly use other fold bodies.
        grid=sorted({x for f,g,a,b in train for x in f}|{2.0})
        h=_best(train,grid)
        thresholds.append(h)
        for twins in test:
            ok=[]
            for f,g,a,b in twins:
                hits=sum((x>=h)==y for x,y in zip(f,g,strict=True))
                ok.append(hits==len(g))
                total['correct_slots']+=hits
                total['slots']+=len(g)
                total['row_masks_correct']+=hits==len(g)
                total['row_any_scalar_threshold_can_be_perfect']+=a>b
                total['rows']+=1
            total['pair_both_masks_correct']+=all(ok)
            total['pairs']+=1
    return dict(metrics=total,train_thresholds=thresholds)


def audit(seed,steps,entries):
    sf,source_hash=load_functions('neural_text_group_lexical_v102.py',
        {'_sets','_longest','_per_number'},{'FEATURES','BOUNDARY'})
    tf,tokenizer_hash=load_functions('neural_transfer_story.py',{'tokenize'},{'TOKEN','DIGIT','MAX_TOKENS','MAX_NUMBERS'})
    feature=sf['_per_number']; tokenize=tf['tokenize']; names=sf['FEATURES']
    data={'active':[],'control':[]}
    moved=Counter()
    for step in range(1,steps+1):
        train=batch(seed,step,entries)
        for a,b in zip(train[::2],train[1::2],strict=True):
            grouped={arm:[] for arm in data}
            assert a['prompt'].partition(MARKER)[0]==b['prompt'].partition(MARKER)[0]
            shifts=[]
            for row in (a,b):
                tokens,nums,_,q0,_=tokenize(row['prompt'])
                numeric=tuple(int(tokens[i]) for i in nums)
                assert numeric==tuple(row['values'])
                body=tokens[:q0]
                # Exactly the architecture's SHA body rotation.
                key='\x1f'.join(body).encode()
                shift=1+int.from_bytes(sha256(b'v102-clause-rotation\0'+key).digest()[:8],'big')%(len(nums)-1)
                foldsafe=' '.join('<n>' if w.isdigit() else w for w in body)
                fold=int.from_bytes(sha256(foldsafe.encode()).digest()[:8],'big')%6
                k=[tuple(unpack('f',pack('f',y))[0] for y in x) for x in feature(tokens,nums,q0)]
                perm=k[shift:]+k[:shift]
                shifts.append((shift,fold))
                moved['total_slots']+=len(k)
                moved['changed_feature_vector_slots']+=sum(x!=y for x,y in zip(k,perm,strict=True))
                moved['changed_feature_vectors_row']+=k!=perm
                g=tuple(row['eligible'])
                grouped['active'].append((tuple(zip(*k)),g))
                grouped['control'].append((tuple(zip(*perm)),g))
            if shifts[0]!=shifts[1]:raise ValueError('group twin views split folds or rotation')
            for arm in data:data[arm].append((shifts[0][1],grouped[arm]))
    return dict(seed=seed,steps=steps,batch_size=entries,feature_shift=moved,
                lex_arch_sha256=source_hash,raw_tokenizer_source_sha256=tokenizer_hash,
                methods={arm:{name:_cv(rows,j) for j,name in enumerate(names)} for arm,rows in data.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=180)
    p.add_argument('--batch',type=int,default=24)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if not 12<=a.steps<=600:raise ValueError('invalid finite audit schedule')
    a.out.write_text(json.dumps(dict(scope='V101 TRAIN only, one scalar threshold per feature and arm, six normalized whole-body folds, no neural fit or held',seeds=[audit(s,a.steps,a.batch) for s in (37,83)]),sort_keys=True,indent=2)+'\n')
