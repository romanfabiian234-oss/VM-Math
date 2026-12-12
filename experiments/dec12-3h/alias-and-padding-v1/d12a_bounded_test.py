"""Known-scope proof and abstention regression for explicit-name binding only."""
from pathlib import Path
from collections import Counter
import torch
import json,argparse,re
from d12a_bounded_alias import AliasProbe,bind
from d12a_historical import history,answer
from neural_text_digit_selection_v99 import number_strings
from train_neural_text_alias_twohop_v104 import score_row
from experiment_queue import atomic
def panels():
    for n,r,t in history():yield n,r
    for f in sorted(Path('tests/fixtures').glob('vm_text_digit_*.json')):
        if 'v106' in f.name or 'support_v104' in f.name:continue
        yield f.stem,json.loads(f.read_bytes())['items']
def negatives():
    facts='North Bay had 7 bags. North Bay had 21 bags. West Bay had 12 bags. West Bay had 22 bags.'
    name='Cove labels North Bay. Dune labels West Bay.'
    q='What is the smallest reading for Cove?'
    for d in ['Cove never labels North Bay. Dune labels West Bay.',
              'Cove labels North Bay. Cove labels West Bay.',
              'Cove labels North Bay or West Bay. Dune labels West Bay.',
              'Cove labels North Bay. Dune labels West Bay. Cove labels West Bay.',
              'Cove labels North Bay.','Nook labels North Bay. Dune labels West Bay.']:
        yield ' '.join([facts,d,q])
    for f in [facts.replace('had 7','had 7 or 8'),facts.replace('7','7.1'),facts.replace('had 7','never had 7')]:
        yield ' '.join([f,name,q])
    for h in [q.replace('Cove','Cove or Dune'),q.replace('Cove','anything except Cove')]:
        yield ' '.join([facts,name,h])
def main():
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(a.threads)
    neg=list(negatives());assert not any(bind(t) is not None for t in neg)
    records=[]
    with torch.inference_mode():
        for seed in [37,83]:
            model=AliasProbe(seed)
            for name,rows in panels():
                s=Counter()
                for r in rows:
                    t=r['prompt'];d=number_strings(t)
                    z=model(t);orig=score_row(model.language,t)
                    before=answer(model.comparator,d,orig['eligible_indices'],orig['intent'])
                    gold=r['answer_index'];used=z['status']=='candidate'
                    after=z['answer_index'] if used else before
                    group=[i for i,k in enumerate(r['eligible']) if k]
                    s.update(total=1,baseline=before==gold,proposed_if_guarded=after==gold,admitted=used,
                         extra_slots=len(set(z['eligible_indices'])-set(group)),missed_when_admitted=used*len(set(group)-set(z['eligible_indices'])),
                         all_bindings=used and z['eligible_indices']==group,correct_when_admitted=used and after==gold,
                         regression=before==gold and after!=gold,recovery=before!=gold and after==gold)
                records.append(dict(seed=seed,panel=name,**s))
    atomic(a.out,dict(route='bounded_alias_specialist_deployment_regression',abstention_controls=len(neg),records=records))
if __name__=='__main__':main()
