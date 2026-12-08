"""Exact V79 TRAIN exposure schedules and descriptive dataset concentration."""
import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from vm_gsm8k_grounded_dag_v79 import SOURCE_PATH,TOKEN,training_rows

TRAINER=Path(__file__).with_name('train_neural_grounded_dag_v79.py')


def exact_draw(trainer=TRAINER):
    """Execute only the local pinned trainer's single draw function, not model imports."""
    raw=trainer.read_bytes()
    parsed=ast.parse(raw)
    selected=[n for n in parsed.body if isinstance(n,ast.FunctionDef) and n.name=='draw' or
              isinstance(n,ast.Assign) and [ast.unparse(t) for t in n.targets]==['BATCH']]
    if len(selected)!=2:
        raise ValueError('expected one draw function and one BATCH constant')
    state={'np':np}
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(trainer),'exec'),state)
    return state['draw'],state['BATCH'],sha256(raw).hexdigest(),sha256(ast.unparse(selected[-1]).encode()).hexdigest()


def qtiles(counts):
    ordered=sorted(map(int,counts))
    def q(p):
        # Lower nearest order statistic, defined without interpolation.
        return ordered[(len(ordered)-1)*p//100]
    return dict(min=ordered[0],p10=q(10),p50=q(50),p90=q(90),max=ordered[-1])


def shape(raw, mode):
    tokens=TOKEN.findall(raw.lower())
    if mode=='exact_tokens':
        return ' '.join(tokens)
    if mode=='masked_digits_tokens':
        return ' '.join('<number>' if t.isdigit() else t for t in tokens)
    if mode=='masked_digits_words_only':
        return ' '.join('<number>' if t.isdigit() else t for t in tokens if t.isdigit() or any(c.isalpha() for c in t))
    raise ValueError('unrecognized normalization')


def frequency(receipts):
    counts=Counter(receipts)
    return dict(groups=len(counts),singleton_groups=sum(v==1 for v in counts.values()),
                rows_in_non_singletons=sum(v for v in counts.values() if v>1),
                max_group=max(counts.values()),top_five_sizes=sorted(counts.values(),reverse=True)[:5])


def audit(source=SOURCE_PATH):
    rows=training_rows(source,limit=127,include_division=False)
    draw,batch,trainer_fingerprint,sampler_fingerprint=exact_draw()
    if len(rows)!=381 or batch!=24:
        raise ValueError('unexpected frozen V79 training selection or batch')
    depth=Counter()
    op_sequence=Counter()
    roles=Counter()
    candidates=Counter()
    selected=Counter()
    ask_groups=[]
    geom=[]
    for r in rows:
        nums=r['numeric_token_indices']
        n=len(r['path']); depth[n]+=1
        opseq=''.join(s['op'] for s in r['path'])
        op_sequence[opseq]+=1
        ts=TOKEN.findall(r['prompt'].lower())
        q0=1+max((i for i,t in enumerate(ts[:-1]) if t in ('.','!','?')),default=-1)
        got_question_num=tuple(i for i,j in enumerate(nums) if j>=q0)
        used=frozenset(r['provenance']['used_raw'])
        sides=[]
        for n_step,p in enumerate(r['path']):
            for role in ('left','right'):
                kind,i=p[role]
                roles[f'{n_step+1}/{p["op"]}/{role}/{kind}/{i}']+=1
                if kind=='raw' and i in got_question_num:
                    sides.append(i)
        candidates[f'{len(nums)}/{len(used)}']+=1
        if got_question_num:
            selected['docs_with_question_numerals']+=1
        if sides:
            selected['docs_using_question_numeral']+=1
        selected['question_numeric_mentions']+=len(got_question_num)
        selected['different_used_question_numeric_mentions']+=len(set(sides))
        selected['reference_occurrences_of_question_numbers']+=len(sides)
        selected['docs_with_foils']+=len(used)<len(nums)
        selected['docs_reusing_raw_in_any_action']+=sum(x['left'][0]=='raw' for x in r['path'])+sum(x['right'][0]=='raw' for x in r['path'])>len(used)
        ask_groups.append(' '.join('<number>' if t.isdigit() else t for t in ts[q0:]))
        geom.append((n,len(nums),len(used),opseq,tuple((p['left'],p['right']) for p in r['path'])))
    draw_reports=[]
    for seed in (37,83):
        counts=np.zeros(len(rows),dtype=np.int64)
        order=sha256()
        subset=defaultdict(list)
        for i,r in enumerate(rows):
            subset[len(r['path'])].append(i)
        checkpoints={}
        for step in range(1800):
            indices=draw(seed,step,len(rows))
            np.add.at(counts,indices,1)
            order.update(indices.astype('<i8',copy=False).tobytes())
            if step+1 in (450,1800):
                checkpoints[step+1]=dict(visits=int(counts.sum()),
                     visited_unique=int((counts>0).sum()),per_unique_prompt=qtiles(counts),
                     by_depth={d:qtiles(counts[ids]) for d,ids in subset.items()},
                     index_stream_sha256=order.hexdigest(),
                     visit_histogram=Counter(map(int,counts)))
        draw_reports.append(dict(seed=seed,checkpoints=checkpoints))
    return dict(scope='pinned_V79_TRAIN_only_and_schedule_simulation_not_model_telemetry',
                rows=len(rows),depth=depth,operation_sequence=op_sequence,
                distinct_plan_geometry=frequency(geom),
                exact_prompt_count=len({r['prompt'] for r in rows}),
                text_family_proxies={m:frequency(shape(r['prompt'],m) for r in rows)
                                     for m in ('exact_tokens','masked_digits_tokens','masked_digits_words_only')},
                masked_question_tail_family_proxy=frequency(ask_groups),
                visible_used_counts=candidates,question_and_role_counts=selected,
                numeric_operand_roles=roles,draw_reports=draw_reports,
                trainer_source_sha256=trainer_fingerprint,sampler_AST_sha256=sampler_fingerprint,
                notes='Normalized family counts are exact for stated proxies, not inferred semantic families, independent task count, or verified held overlap. The draw simulator executes exact trusted V79 draw with seeds and original train row order, no training or checkpoints loaded.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit(a.source),sort_keys=True,indent=2)+'\n')
