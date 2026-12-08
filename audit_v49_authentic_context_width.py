"""Punctuation-lattice and width evidence for V49, pinned authentic TRAIN only."""
import argparse
import ast
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
from time import process_time

import vm_authentic_pair_op_data_v41 as first
import vm_authentic_continuation_op_data_v46 as second

HERE=Path(__file__).resolve().parent
CAPS=(64,96,112,124,125,128,160,192)


def _tokenizer():
    """Use only the shared pure tokenizer, not model imports or a trained scorer."""
    blob=(HERE/'neural_transfer_story.py').read_bytes()
    parsed=ast.parse(blob)
    names={'TOKEN','DIGIT','MAX_TOKENS','MAX_NUMBERS'}
    isolated=[]
    for node in parsed.body:
        if isinstance(node,ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0],ast.Name):
            name=node.targets[0].id
            if name in names:
                isolated.append(node)
                names.remove(name)
        elif isinstance(node,ast.FunctionDef) and node.name=='tokenize':
            isolated.append(node)
    assert not names and len(isolated)==5
    env={'re':re}
    exec(compile(ast.Module(body=isolated,type_ignores=[]),'shared_transfer_tokenizer_only','exec'),env)
    return env['tokenize'],env['MAX_TOKENS'],sha256(blob).hexdigest(),sha256(
        ast.dump(isolated[-1],annotate_fields=True,include_attributes=False).encode()).hexdigest()


def _summary(xs):
    if not xs:
        return None
    ordered=sorted(xs)
    return {'n':len(xs),'min':ordered[0],'median':median(xs),
            'p90_nearest_rank':ordered[(9*len(xs)+9)//10-1],'max':ordered[-1]}


def _lattice(rows,tokenize,continuation):
    widths=[]; segment_widths=[]; segment_counts=[]; num_widths=[]; q_widths=[]
    pair_distance=[]; pair_distance_cross=[]; next_nearest=[]; next_farthest=[]
    next_cross_nearest=[]; next_cross_farthest=[]
    relation=Counter(); punct=Counter(); cross_pair_by_op=Counter(); continuation_by_op=Counter()
    dense=local=0
    text_hash=sha256(json.dumps(sorted(r['text'] for r in rows),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    for row in rows:
        ts,nums,segs,q0,_=tokenize(row['text'])
        assert nums==row['numeric_token_indices']
        l=len(ts); s=Counter(segs)
        assert l==sum(s.values())
        widths.append(l); segment_widths.extend(s.values()); segment_counts.append(len(s))
        num_widths.append(len(nums)); q_widths.append(l-q0)
        punct.update(t for t in ts if t in ('.','!','?'))
        dense+=l*l; local+=sum(v*v for v in s.values())
        pair=row['first_pair'] if continuation else row['ordered_operands']
        i,j=(nums[k] for k in pair)
        op=row['first_op'] if continuation else row['operator']
        distance=abs(i-j)
        pair_distance.append(distance)
        if segs[i]!=segs[j]:
            pair_distance_cross.append(distance)
            cross_pair_by_op[op]+=1
        if continuation:
            k=nums[row['second_pointer']]
            a,b=sorted((abs(k-i),abs(k-j)))
            next_nearest.append(a);next_farthest.append(b)
            if segs[k] not in (segs[i],segs[j]):
                relation['next_outside_both_first_operand_segments']+=1
                continuation_by_op[row['second_op']]+=1
                next_cross_nearest.append(a);next_cross_farthest.append(b)
            elif segs[i]==segs[j]==segs[k]:
                relation['all_operands_same_segment']+=1
            else:
                relation['next_shares_one_first_operand_segment']+=1
    batches=[widths[i:i+8] for i in range(0,len(widths),8)]
    cutoff={str(n):sum(w>n for w in widths) for n in CAPS}
    return {'rows':len(rows),'sorted_text_sha256':text_hash,
            'token_width':_summary(widths),'token_width_exact_histogram':dict(sorted(Counter(widths).items())),
            'punctuation_boundary_token_counts':dict(punct),
            'punctuation_segments_per_row':_summary(segment_counts),
            'punctuation_segments_per_row_histogram':dict(sorted(Counter(segment_counts).items())),
            'punctuation_segment_lengths':_summary(segment_widths),
            'punctuation_segment_length_histogram':dict(sorted(Counter(segment_widths).items())),
            'question_token_width':_summary(q_widths),'raw_numeric_candidate_count':_summary(num_widths),
            'first_pair_token_distance':_summary(pair_distance),'first_pair_cross_segment_token_distance':_summary(pair_distance_cross),
            'first_pair_cross_segment_count':len(pair_distance_cross),'first_pair_cross_segment_by_op':dict(cross_pair_by_op),
            'next_operand_segment_relation':dict(relation),'next_cross_to_both_by_op':dict(continuation_by_op),
            'next_operand_nearest_first_token_distance':_summary(next_nearest),
            'next_operand_farthest_first_token_distance':_summary(next_farthest),
            'next_operand_cross_segment_nearest_first_token_distance':_summary(next_cross_nearest),
            'next_operand_cross_segment_farthest_first_token_distance':_summary(next_cross_farthest),
            'rows_omitted_by_hypothetical_hard_cap':cutoff,
            'unpadded_dense_score_cells':dense,'unpadded_local_allowed_cells':local,
            'unpadded_global_only_cells':dense-local,'local_permitted_fraction':local/dense,
            'illustrative_source_order_batches_of_8_padded_cells_in_either_dense_arm':
                sum(len(b)*max(b)**2 for b in batches)}


def audit_source(source=first.SOURCE_PATH):
    started=process_time()
    tokenize,cap,tokfile,tokfn=_tokenizer()
    a=first.training_rows(source=source,limit=127); b=second.training_rows(source=source)
    assert len(a)==596 and len(b)==109 and not {r['id'] for r in a}&{r['id'] for r in b}
    summaries={'first_V41_TRAIN':_lattice(a,tokenize,False),'second_V46_TRAIN':_lattice(b,tokenize,True)}
    maximum=max(r['token_width']['max'] for r in summaries.values())
    return {'source_sha256':first.SOURCE_SHA256,'source_commit':first.SOURCE_COMMIT,'split':'TRAIN only',
            'tokenizer_source_sha256':tokfile,'tokenizer_function_ast_sha256':tokfn,
            'repository_token_cap':cap,'authentic_TRAIN_max':maximum,'rounded_authentic_TRAIN_no_loss_cap':128,
            'results':summaries,'limitations':[
                'Sentence segments follow the actual punctuation tokenizer, not a linguistic parser.',
                'The V49 local mask restricts access, but current score and value products are dense padded matrices in both arms.',
                'Cells are deterministic proportional geometry, not measured FLOPs, time or memory.',
                '128 is a safe cap for these authentic TRAIN rows only; neither synthetic V37 nor any held/eval is audited here.',
                'Keep the current shared cap when scoring independent content, or verify a cap without its labels under an approved separate protocol.',
            ],'cpu_seconds':process_time()-started}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=first.SOURCE_PATH)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    a.out.write_text(json.dumps(audit_source(a.source),sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    main()
