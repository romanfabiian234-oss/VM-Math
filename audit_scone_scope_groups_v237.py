"""Strict cross-file public-key plus content proof for ScoNe four-way scope groups."""
import argparse,csv,io,json,re
from pathlib import Path
from collections import Counter
from hashlib import sha256
from experiment_queue import atomic
REV='b02532a2f4185c6118a57a148455e0750592d8c8'
PINS={
 'train-no_negation':'7eace991e9054b491918c176f5f038c7fed6eb0ac529a0ff0c7b713397a0672c',
 'train-one_not_scoped':'f80d23ada21d3a8f2e04fd436774c92f8918ba73bf1f9183d3912f17648149e4',
 'test-no_negation':'4027aa515f9225da7a3d598a3dff5b82d224850eaf0c28eea30e40eb3759963d',
 'test-one_not_scoped':'7177ff1e8c86eed3c7d2e1b622add7d16e318a303f2e99393918f9bfd7336e43'}
def normalized(x):return ' '.join(x.casefold().split())
def build(root):
 summary={};allrows={};seen=set();allg=set()
 for s in ('train','test'):
    base,edited=({}, {})
    for n,out in (('no_negation',base),('one_not_scoped',edited)):
        name=s+'-'+n
        x=(root/(name+'.csv')).read_bytes();assert sha256(x).hexdigest()==PINS[name]
        for r in csv.DictReader(io.StringIO(x.decode('utf8'))):
            assert r[''] not in out
            out[r['']]=r
    cc=Counter();results=[];g=set()
    for k,r in base.items():
        t=edited.get(k)
        if not t:cc['unpaired']+=1;continue
        check=('group_index','sentence1_lex','sentence2_lex','gold_label','gold_label_edited')
        if any(r[z]!=t[z] for z in check):cc['mismatch']+=1;continue
        if {r['gold_label'],r['gold_label_edited']}!={'entailment','neutral'}:cc['invalid_labels']+=1;continue
        rows=[tuple(normalized(z['sentence'+i+suffix]) for i in ('1','2'))
            for z in (r,t) for suffix in ('','_edited')]
        if not all(all(q) for q in rows) or len(set(rows))!=4:cc['bad_content']+=1;continue
        if set(rows)&seen:cc['crosssplit_pair_overlap']+=1;continue
        g.add(r['group_index']);cc['base_'+r['gold_label']]+=1
        results.append((k,r['group_index'],rows,r['gold_label']))
    seen.update(x for _,_,r,_ in results for x in r)
    allrows[s]=results
    summary[s]=dict(cc,rows=len(results),author_group_ids=len(g),seal=sha256(json.dumps(results,separators=(',',':')).encode()).hexdigest())
 return dict(revision=REV,admitted=summary['train']['rows']>=200 and summary['test']['rows']>=60 and summary['test']['author_group_ids']>=3,splits=summary),allrows
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',choices=[1],type=int,required=True)
 a=p.parse_args();atomic(a.out,build(a.root)[0])
