"""Matched sentence-split sensitivity probe on frozen V104, no additional training."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from audit_neural_text_alias_twohop_v104 import check as feature_proof
from audit_neural_text_digit_selection_v99 import run
from neural_transfer_story import tokenize

FORM=re.compile(r"[A-Za-z]+ names the [A-Za-z]+(?: [A-Za-z]+)+ collection\.")


def rearrange(text,mode):
    if mode not in ('split','merged'):
        raise ValueError('unknown clause style')
    sentences=re.split(r'(?<=[.!?]) +',text)
    ids=[i for i,s in enumerate(sentences[:-1]) if FORM.fullmatch(s)]
    if len(ids)!=2:
        raise ValueError('expected exactly two explicit support declarations')
    a,b=ids
    one,two=(sentences[i] for i in (a,b))
    if re.search('[0-9]',one+two):
        raise ValueError('alias statement unexpectedly contains a number')
    definitions=[one,two] if mode=='split' else [one[:-1]+' and '+two]
    updated=' '.join(sentences[:a]+definitions+sentences[a+1:b]+sentences[b+1:])
    old,new=tokenize(text),tokenize(updated)
    if [old[0][i] for i in old[1]]!=[new[0][i] for i in new[1]] or old[0][old[3]:]!=new[0][new[3]:]:
        raise ValueError('same-story intervention changed numeral order or question')
    return updated


if __name__=='__main__':
    from train_neural_text_alias_twohop_v104 import load_model,score_row
    p=ArgumentParser(description=__doc__)
    for k in ('weights','comparator','proof','fixture','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--fixture-sha',required=True);p.add_argument('--seed',type=int,choices=(37,83),required=True)
    p.add_argument('--style',choices=('split','merged'),required=True);p.add_argument('--arm',choices=('active','control'),required=True)
    p.add_argument('--threads',type=int,choices=(1,),default=1);a=p.parse_args()
    original=a.fixture.read_bytes();source=sha256(original).hexdigest()
    if source!=a.fixture_sha:
        raise ValueError('support panel does not match sealed source')
    rows=json.loads(original)['items']
    if len(rows)!=24 or any(r.get('bridge_depth')!=2 for r in rows):
        raise ValueError('wrong original support panel')
    derived=[dict(r,prompt=rearrange(r['prompt'],a.style)) for r in rows]
    def guarded(path):
        model,cfg=load_model(path)
        if cfg['arm']!=a.arm:raise ValueError('wrong V104 model')
        return model,cfg
    def receipt(data):
        return dict(feature_proof(data),original_fixture_sha256=source,style=a.style,diagnostic_not_new_holdout=True)
    with TemporaryDirectory(prefix='vm-v105-clause-') as tmp:
        a.fixture=Path(tmp)/'case.json'
        b=json.dumps({'items':derived},ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()
        a.fixture.write_bytes(b);a.fixture_sha=sha256(b).hexdigest()
        run(a,model_api=(guarded,score_row),min_rows=24,preflight=receipt)
