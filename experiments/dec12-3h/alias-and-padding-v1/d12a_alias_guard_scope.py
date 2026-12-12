"""Adversarial abstention scope for the opt-in deterministic name matcher.
Unsupported formats only, no new positive language transfer benchmark."""
from d12a_bounded_test import bind,panels,negatives
from collections import Counter
from experiment_queue import atomic
from pathlib import Path
import hashlib,re,argparse,torch

def synthetic():
    facts='North Bay had 7 bags. North Bay had 21 bags. West Bay had 12 bags. West Bay had 22 bags.'
    names='Cove labels North Bay. Dune labels West Bay.'
    q='What is the smallest reading for Cove?'
    sample=' '.join((facts,names,q))
    for word in ['−7','-7','+.7','+7','$−7','+($7)','(−7)','7%','7 percent','−[7]','~7','7a','A7','\uFF17','7_000','07','0'*23+'7','9'*200]:
        yield 'numeric',sample.replace('7',word)
    for qualifier in ['Cove does not apply.','Cove is not valid.','Ignore Cove.','Cove never qualifies.','Cove was replaced.','Disregard Cove.','Cove is obsolete.','Cove was retired.','Neither label is current.','Cove is canceled.','No labels apply.']:
        yield 'cancellation',' '.join((facts,names,qualifier,q))
    for question in ['What are the smallest and largest readings for Cove?','What is the sum for Cove?','What is the difference for Cove?','How many records for Cove?','What is the second largest reading for Cove?','What is the largest reading for Cove or East?','What average does Cove have?']:
        yield 'goal',' '.join((facts,names,question))
    yield 'tie',sample.replace('21 bags','7 bags')
    for text in [None,123,'','x '*230+sample,'x'*5000+' '+sample]:
        yield 'invalid',text
    for p in negatives():yield 'old',p

def tally(fn):
    table={}
    for name,q in synthetic():
        row=table.setdefault(name,Counter())
        try:used=fn(q)is not None
        except (TypeError,ValueError,IndexError):row.update(n=1,error=1);continue
        row.update(n=1,admitted=used,declined=not used)
    return table
def run(a):
    synt=tally(bind)
    hist={}
    for name,rows in panels():
        selected=[r['prompt']for r in rows if bind(r['prompt'])is not None]
        hist[name]=dict(total=len(rows),accepted=len(selected),slot_count=dict(Counter(len(re.findall('[0-9]+',s))for s in selected)),
            max_digits=max((len(x)for t in selected for x in re.findall('[0-9]+',t)),default=0))
    atomic(a.out,dict(route='alias_scope_hazards',results=synt,history=hist,code=hashlib.sha256(Path('d12a_bounded_alias.py').read_bytes()).hexdigest(),
       admitted=any(r['admitted']+r['error']>0 for r in synt.values()),note='Invented unsupported inputs at the explicit-name matcher, not assertions of incorrect prior end-to-end numeric solutions. Any acceptance or exception motivates a stricter opt-in guard.'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--threads',type=int)
    a=p.parse_args();torch.set_num_threads(a.threads);run(a)
