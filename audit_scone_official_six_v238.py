"""Verified six official ScoNe categories, labels and cross-split anchors."""
import argparse,csv,io,json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from audit_scone_scope_groups_v237 import normalized,PINS as A,REV
from experiment_queue import atomic
CATS=['no_negation','one_not_scoped','two_not_scoped','two_scoped','one_scoped','one_scoped_one_not_scoped']
PINS=dict(A,**{
 'test-one_scoped':'58d18c16f62c693c450e817aa5d291e83f92527e1aab823c466132a4f7ac22f6',
 'test-one_scoped_one_not_scoped':'b76269f6bc1b6d4a5928647bb13a571b5f24a4b3adaccebadee4363f9cea0105',
 'test-two_not_scoped':'46d347ced6e3a7428a13b70f24380ef7a57846327d862bc238955c8bc4d07ef2',
 'test-two_scoped':'797f8ce23b3d7366352a399b855b8668c8e69154055bbd0547b3f1c82d7ef0ef',
 'train-one_scoped':'1a9f0b3e931fe15d20fee63eb5e94a8b7d58cc195839ba4616d363f11c5d55b7',
 'train-one_scoped_one_not_scoped':'51f4a4cd92695593bfb6a7788e08df620b637bda129037654c2130b20c7d871a',
 'train-two_not_scoped':'88003396a41b5aeb0cbc47edaa73dc9581ba0fe7542d3572d1ba8c57dd3bed3e',
 'train-two_scoped':'f394dfb47d5a487e0619d351df37978f56a0a61dae6dc72b8830900c19b78968'})
def build(root):
 allrows={}; report={}; seen_rows=set();seen_lex=set()
 for split in ('train','test'):
    maps=[]
    for cat in CATS:
        key=split+'-'+cat
        raw=(root/(key+'.csv')).read_bytes(); assert sha256(raw).hexdigest()==PINS[key]
        rows=list(csv.DictReader(io.StringIO(raw.decode('utf8'))))
        m={r['']:r for r in rows}; assert len(m)==len(rows)
        maps.append(m)
    c=Counter();groups=[];group_ids=set()
    for key,origin in maps[0].items():
        if not all(key in mm for mm in maps):c['missing']+=1;continue
        lex=tuple(normalized(origin[v]) for v in ('sentence1_lex','sentence2_lex'))
        items=[mm[key] for mm in maps]
        if any(tuple(normalized(r[v]) for v in ('sentence1_lex','sentence2_lex'))!=lex for r in items):
            c['lex_mismatch']+=1;continue
        if any(r.get('group_index',origin['group_index'])!=origin['group_index'] for r in items):
            c['group_id_mismatch']+=1;continue
        data=[];yy=[]
        for cat,r in zip(CATS,items):
            tail='' if cat=='one_scoped' else '_edited'
            data.append(tuple(normalized(r['sentence'+i+tail]) for i in ('1','2')))
            yy.append(r['gold_label'+tail])
        if len(set(data))!=6 or not all(all(p) for p in data):c['nondistinct_input']+=1;continue
        if not (set(yy)=={'neutral','entailment'} and all(y==yy[0] for y in yy[:4]) and yy[4]==yy[5]!=yy[0]):
            c['label_disagreement']+=1;continue
        if set(data)&seen_rows:c['exact_text_overlap']+=1;continue
        seen=lex in seen_lex;c['lex_seen']+=seen
        group_ids.add(origin['group_index'])
        groups.append((lex,data,tuple(int(y=='entailment') for y in yy),seen))
    if split=='train':
        seen_lex={lx for lx,*_ in groups};seen_rows={p for _,r,_,_ in groups for p in r}
    allrows[split]=groups
    report[split]=dict(c,total=len(groups),unseen_lex=sum(not s for *_,s in groups),author_group_ids=len(group_ids),
                       seal=sha256(json.dumps(groups,separators=(',',':')).encode()).hexdigest())
 t=report['test']
 return dict(revision=REV,categories=CATS,splits=report,
   admitted=report['train']['total']>=250 and t['total']>=80 and t['unseen_lex']>=40 and t['author_group_ids']>=2),allrows
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--threads',required=True,type=int,choices=[1])
 a=p.parse_args();atomic(a.out,build(a.root)[0])
