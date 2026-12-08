"""Explicit declared aliases, with fixed-query definition reversal diagnosis."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import torch
from audit_neural_text_digit_selection_v99 import run
from neural_text_group_lexical_v102 import collate
from neural_transfer_story import tokenize


def check(rows):
    grouped=defaultdict(list)
    for row in rows:
        if row.get('pair_id') is not None:grouped[row['pair_id']].append(row)
    proof=dict(definition_swap_pairs=0,definition_swap_lexical_features_equal=0,query_swap_pairs=0)
    for u,v in grouped.values():
        kind=u.get('pair_family')
        if kind!=v.get('pair_family'):raise ValueError('stratum mismatch')
        if kind not in ('definition_swap','query_swap'):continue
        if u['values']!=v['values'] or u['intent']!=v['intent'] or u['answer_index']==v['answer_index']:
            raise ValueError('not an informative alias twin')
        x,y=tokenize(u['prompt']),tokenize(v['prompt'])
        if kind=='definition_swap':
            proof['definition_swap_pairs']+=1
            if x[0][x[3]:]!=y[0][y[3]:]:raise ValueError('definition swap changed raw query')
            f=collate([u['prompt'],v['prompt']],arm='active')['lexical_features']
            proof['definition_swap_lexical_features_equal']+=int(torch.equal(f[0],f[1]))
        else:
            proof['query_swap_pairs']+=1
            if x[0][:x[3]]!=y[0][:y[3]]:raise ValueError('query swap changed raw body')
    return proof


if __name__=='__main__':
    from train_neural_text_alias_bridges_v103 import load_model,score_row
    p=ArgumentParser(description=__doc__)
    for k in ('weights','comparator','proof','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture-sha',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--arm',choices=('active','control'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);a=p.parse_args()
    def guarded_load(path):
        model,cfg=load_model(path)
        if cfg['arm']!=a.arm:raise ValueError('wrong frozen arm')
        return model,cfg
    run(a,model_api=(guarded_load,score_row),min_rows=24,preflight=check)
