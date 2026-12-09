"""Count publisher keyed exercises and distinct worked examples without ingesting them."""
import argparse
from hashlib import sha256
from pathlib import Path
from lxml import html
from experiment_queue import atomic
PIN={
'5-4-solve-applications-with-systems-of-equations':'0312dddd5db4ce97b317947be7b6701b80343c457c0d9ec832bf490c8e01c6a8',
'5-5-solve-mixture-applications-with-systems-of-equations':'0ddd9f4706ebf4672ec662dcaac8dba21578051e89b97b4e42e5bc1e6e016222',
'chapter-5':'6b60e9ce606e0423fb92c6917f2a3a552114e4c7f94b67a7a4711ca247d53d21',
'preface':'42fbb4718c7d8b833afb92e15ed8f81fad0d475d227cb3b1a7922c6a82ac0f7c'}
def inspect(root):
    p={}
    for k,d in PIN.items():
        b=(root/(k+'.html')).read_bytes();assert sha256(b).hexdigest()==d;p[k]=html.fromstring(b)
    keys={x.get('id','') for x in p['chapter-5'].xpath('//*[@data-type="solution"][@id]')}
    r={}
    for k,h in p.items():
        if not k.startswith('5-'):continue
        ex=h.xpath('//*[@data-type="exercise"][@id]');assert len({x.get('id') for x in ex})==len(ex)
        examples=h.xpath('//*[@data-type="example"]')
        worked=[x for x in examples if x.xpath('.//*[@data-type="solution"]')]
        linked=[x for x in ex if x.get('id')+'-solution' in keys]
        r[k]=dict(numbered_or_raw_exercises=len(ex),exact_id_answer_key=len(linked),
                  worked_examples=len(worked),worked_example_with_math_markup=sum(bool(x.xpath('.//*[@data-type="solution"]//*[local-name()="math"]')) for x in worked))
    return dict(section_counts=r,source_sha=PIN,fit_admitted=False,
                scope='one edition, two chapters sections, source alignment only; no independent evaluation')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args()
    atomic(a.out,inspect(a.source))
