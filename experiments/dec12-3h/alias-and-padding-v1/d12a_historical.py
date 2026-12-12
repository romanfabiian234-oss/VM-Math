"""Reproduce V104–106 scores and freeze the two original networks.
Scorer intentionally does not pass any row fields except the prompt to inference."""
import argparse,collections,gzip,hashlib,json,time
from pathlib import Path
import torch
from neural_text_digit_selection_v99 import number_strings
from neural_digit_selection_v98 import pick
from train_neural_text_alias_twohop_v104 import load_model,score_row
from train_neural_digit_relation_v97 import load_model as load_comparator
from audit_neural_text_digit_selection_v99 import check
from audit_neural_text_alias_clause_scope_v105 import rearrange
from experiment_queue import atomic
SHA=lambda b:hashlib.sha256(b).hexdigest()
def original(k,seed):
    return json.loads(gzip.decompress(Path('reports',k+'-active-'+str(seed)+'.json.gz').read_bytes()))
def frozen(seed):
    w=Path('checkpoints',f'text-alias-twohop-v104-fit-active-{seed}-step600-weights.npz')
    c=Path('checkpoints',f'digit-relation-v97-fit-active-{seed}-step600-weights.npz')
    h=original('text-alias-natural-v106',seed)
    assert SHA(w.read_bytes())==h['weights_sha256'] and SHA(c.read_bytes())==h['comparator_sha256']
    proof=original('digit-relation-v97-held',seed)
    assert proof['certificate']['finite_table_exact'] and proof['weights_sha256']==h['comparator_sha256']
    net,meta=load_model(w)
    comp,cmeta=load_comparator(c)
    assert meta['seed']==cmeta['seed']==seed
    return net,comp
def history():
    names=['support','split','merged','natural']
    fixtures=['vm_text_digit_alias_twohop_support_v104.json']*3+['vm_text_digit_alias_natural_v106_independent.json']
    tables=['text-alias-twohop-v104-support','text-alias-clauses-v105-split','text-alias-clauses-v105-merged','text-alias-natural-v106']
    for name,fn,t in zip(names,fixtures,tables):
        data=Path('tests/fixtures',fn).read_bytes()
        assert SHA(data)==('7e1f3d704116d1be04e2880213a70078b9ae6bf4cfa117b6ac9d9bc1e4e612c8' if name=='natural' else '28c9367f5155045457a097ddee2ecc5253afc39fa6e484f0104c2e82de1b1924')
        rows=json.loads(data)['items']
        if name in ('split','merged'):
            rows=[dict(r,prompt=rearrange(r['prompt'],name)) for r in rows]
        yield name,rows,t
def answer(comp,digits,ids,goal):
    if not ids:return None
    width=max(len(digits[i]) for i in ids)
    z=torch.tensor([[[int(c) for c in digits[i].zfill(width)] for i in ids]],dtype=torch.long)
    return ids[int(pick(comp,z,'max' if goal else 'min')[0])]
def score(comp,rows,predictions):
    stats=collections.Counter(); bypair=collections.defaultdict(list)
    for r,p in zip(rows,predictions,strict=True):
        digits,g=check(r)
        ids=p['eligible_indices']; goal=p['intent']
        a=answer(comp,digits,ids,goal)
        y=r['answer_index']
        assert answer(comp,digits,g,r['intent'])==y
        stats.update(rows=1,composed_correct=a==y,eligible_exact=g==ids,goal_exact=goal==r['intent'],
            direct_correct=p.get('direct_index')==y,refused=a is None)
        bypair[r['pair_id']].append((a==y,g==ids))
    assert all(len(v)==2 for v in bypair.values())
    stats.update(pairs=len(bypair),both_composed=sum(all(a for a,b in v) for v in bypair.values()),
                 both_bindings_exact=sum(all(b for a,b in v) for v in bypair.values()))
    return dict(stats)
def baseline(net,rows):
    return [score_row(net,r['prompt']) for r in rows]
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    results=[]
    with torch.inference_mode():
        for seed in (37,83):
            net,comp=frozen(seed)
            for name,rows,t in history():
                s=score(comp,rows,baseline(net,rows))
                old=original(t,seed)['results']
                assert all(old['paired' if k.startswith('both_') or k=='pairs' else 'all'][k]==v for k,v in s.items())
                results.append(dict(seed=seed,panel=name,**s))
    atomic(a.out,dict(route='dec8_frozen_same_eligibility_intent_comparator_pair_metric',replayed=results))
if __name__=='__main__':main()
