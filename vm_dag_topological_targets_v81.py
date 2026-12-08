"""Enumeration and TRAIN-only audit of numbering-equivalent V79 DAGs."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path

from vm_gsm8k_grounded_dag_v79 import training_rows, SOURCE_PATH, apply


def _validated_deps(path):
    if not 2 <= len(path) <= 4:
        raise ValueError('require 2–4 operations')
    deps=[]
    for i,node in enumerate(path):
        if set(node)!= {'op','left','right'} or node['op'] not in ('+','-','*'):
            raise ValueError('unsupported operation or fields')
        refs=set()
        for which in ('left','right'):
            kind,j=node[which]
            if type(j) is not int or j<0 or kind not in ('raw','step'):
                raise ValueError('invalid operand reference')
            if kind=='step':
                if j>=i:
                    raise ValueError('forward or circular dependency')
                refs.add(j)
        deps.append(refs)
    ancestors={len(path)-1}
    for i in reversed(range(len(path))):
        if i in ancestors:
            ancestors.update(deps[i])
    if len(ancestors)!=len(path):
        raise ValueError('every operation must contribute to the final result')
    return deps


def _indexed_variants(path):
    deps=_validated_deps(path)
    seen=set()
    for order in permutations(range(len(path))):
        remap={old:new for new,old in enumerate(order)}
        if any(remap[p]>=remap[cur] for cur,prior in enumerate(deps) for p in prior):
            continue
        result=[]
        signature=[]
        for old in order:
            node=path[old]
            def ref(key):
                kind,i=node[key]
                return kind,remap[i] if kind=='step' else i
            left,right=ref('left'),ref('right')
            result.append(dict(op=node['op'],left=left,right=right))
            signature.append((node['op'],left,right))
        key=tuple(signature)
        if key not in seen:
            seen.add(key)
            yield order,tuple(result)


def equivalent_paths(path):
    """Ordered unique equivalent programs, authored numbering first."""
    return tuple(p for _,p in _indexed_variants(path))


def census(source=SOURCE_PATH):
    rows=training_rows(source=source,limit=127,include_division=False)
    by_depth,by_count,by_merge=Counter(),Counter(),Counter()
    out=[]
    for row in rows:
        path=row['path']
        variants=list(_indexed_variants(path))
        if variants[0][0]!=tuple(range(len(path))) or variants[0][1]!=tuple(path):
            raise ValueError('canonical authored program not first')
        raw=[int(row['prompt'][a:b]) for a,b in row['numeric_char_spans']]
        merge=any(n['left'][0]==n['right'][0]=='step' and n['left']!=n['right'] for n in path)
        for order,program in variants:
            results=[]
            for n in program:
                def value(ref):
                    kind,i=ref
                    return (raw if kind=='raw' else results)[i]
                results.append(apply(value(n['left']),n['op'],value(n['right'])))
            if results[-1]!=row['answer'] or results!=[row['trace'][i] for i in order]:
                raise ValueError('renumbering changed exact trace values')
        n=len(variants)
        by_depth[f'{len(path)}:{n}']+=1
        by_count[n]+=1
        by_merge[f'{str(merge).lower()}:{n}']+=1
        out.append((row['id'],[v for _,v in variants]))
    return dict(split='pinned_V79_TRAIN_only',division=False,bound=127,rows=len(rows),
                variant_total=sum(n*c for n,c in by_count.items()),by_count=by_count,
                by_depth_and_count=by_depth,by_merge_and_count=by_merge,
                label_sha256=sha256(json.dumps(out,sort_keys=True,separators=(',',':')).encode()).hexdigest())


if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--source',type=Path,default=SOURCE_PATH)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.write_text(json.dumps(census(args.source),sort_keys=True,indent=2)+'\n')
