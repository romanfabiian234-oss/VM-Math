"""Read-only schema/ring audit of official GSM-DC dataset-server pilot pages.

The source defines modular arithmetic. An expression without wraparound in
these rows does not turn a modular task into native ordinary-integer gold.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from operator import add, mul, sub
from pathlib import Path
import re
from time import process_time

REPO='https://github.com/yminglai/GSM-DC'
CARD='https://huggingface.co/datasets/YMinglai/GSM-DC-Dataset-Sample'
REVISION='0d17630d006a593ab65d026ed916841ce059f386'
PAPER='https://aclanthology.org/2025.emnlp-main.674.pdf'
BINARY=re.compile(r'=\s*(-?[0-9]+)\s*([+*\-])\s*(-?[0-9]+)\s*=\s*(-?[0-9]+)\s*\.?\s*$')
OP={'+':add,'-':sub,'*':mul}


def audit(paths):
    begin=process_time()
    count=Counter(); final_roots=Counter(); symbols=Counter(); hashes=[]; ids=set(); numbers=Counter()
    for path in map(Path,paths):
        blob=path.read_bytes()
        if len(blob)>12_000_000:
            raise ValueError('pilot page budget exceeded')
        d=json.loads(blob)
        table=d.get('rows')
        if d.get('num_rows_total')!=6300 or not isinstance(table,list) or not 1<=len(table)<=100:
            raise ValueError('unexpected official dataset-server pilot envelope')
        pages=[]
        for wrapped in table:
            idx=wrapped['row_idx']
            if type(idx) is not int or not 0<=idx<6300 or idx in ids:
                raise ValueError('invalid or duplicate row index')
            ids.add(idx);pages.append(idx)
            r=wrapped['row']
            info=r['problem_info']; target=info['question_index']; expected=info['final_answer']
            if not (isinstance(target,list) and 1<=len(target)<=5 and all(type(a) is int for a in target)
                    and type(expected) is int):
                raise ValueError('invalid release fields')
            numbers[expected]+=1
            raw=r.get('problem_text'); steps=r.get('solution_text')
            if not isinstance(raw,list) or not raw or not all(isinstance(x,str) for x in raw) or not isinstance(steps,list) or not steps:
                raise ValueError('missing published language/solution fields')
            count['rows']+=1
            count['full_gold_transcript_present']+=1
            root=r.get('expression_relationships',{}).get(str(tuple(target)))
            if isinstance(root,dict):
                final_roots[f'{root.get("op")}:{len(root.get("children",[]))}']+=1
            else:
                final_roots['unsupported_root_schema']+=1
            m=BINARY.search(steps[-1])
            if not m:
                count['final_text_not_simple_numeric_binary_suffix']+=1
                continue
            aa,op,bb,cc=m.groups();a,b,c=map(int,(aa,bb,cc))
            value=OP[op](a,b)
            symbols[op]+=1;count['final_text_simple_numeric_binary_suffix']+=1
            count['last_numeric_annotation_matches_gold']+=c==expected
            count['native_mod5_replay_matches_gold']+=value%5==expected==c
            count['ordinary_integer_replay_matches_gold_by_coincidence']+=value==expected==c
            count['ordinary_integer_replay_disagrees_with_verified_modular_gold']+=value!=expected and value%5==expected==c
        hashes.append({'min_row':min(pages),'max_row':max(pages),'count':len(pages),'sha256':sha256(blob).hexdigest()})
    return {'official_repository':REPO,'dataset_card':CARD,'observed_HF_revision':REVISION,
            'license':'MIT metadata on author dataset card; no code license inferred',
            'primary_semantics':{'paper':PAPER,'locations':'§3.4 footnote 3, Appendix A.2',
                                 'field':'integers modulo 5, answers 0..4'},
            'published_rows_in_split':6300,'pilot_page_receipts':hashes,'pilot_counts':dict(count),
            'observed_answer_histogram':dict(numbers),'pilot_target_graph_node_operator_and_arity':dict(final_roots),
            'pilot_numeric_suffix_ops':dict(symbols),
            'V59_scope':'ordinary integer +/-/* <=127, uniquely text-grounded final inputs',
            'qualifying_native_ordinary_labels':0,
            'conclusion':'No-go by official semantics. Even numeric coincidences are not native ordinary-integer labels. '
                         'No broader physical role mapping claimed; structured graph and full transcript would be useful '
                         'for a separately scoped modular task only.',
            'limits':['Dataset-server pages sampled, not a full 6300-row census; revision observed via Hugging Face metadata.',
                      'Numeric suffix regex enumerates only directly readable final binary text, not every graph operation.',
                      'No raw records returned or published, no external code executed and no fit.'],
            'cpu_seconds':process_time()-begin}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pages',nargs='+',type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.pages),indent=2,sort_keys=True))


if __name__=='__main__':
    main()
