"""CondaQA pinned released labels; abstain without complete human question groups."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
REV='bd4857f1f2819937f1505925ad8c809544e8e5ef'
PINS=dict(train='f5f8a9d1b64a6c3b111b00d2e125f1d7f4da8b50acfdbc788d2901e2e43d79ec',
          dev='b9ec9ab7453fbdc61fbed988119c03f507341ac495f1f5f95b13b27f59e639a2',
          test='ffd7f4ad85689b2317283430a226cd759c3ccc40070e6a32652e7ae84ae90e8e')
B={'YES','NO'};LABEL={'NO':0,'YES':1,"DON'T KNOW":2}
def norm(s):return ' '.join(s.casefold().split())
def tokens(s):return re.findall(r"[a-z]+(?:['’][a-z]+)?|\d+|[^\w\s]",s.casefold())
def scope(root):
    seen=set();allgroups={};summary={}
    for split,digest in PINS.items():
        raw=(root/(split+'.json')).read_bytes();assert sha256(raw).hexdigest()==digest
        group=defaultdict(list);local=set();blocked=set();ids=set()
        for line in raw.splitlines():
            r=json.loads(line); assert r['SampleID'] not in ids; ids.add(r['SampleID'])
            key=r['PassageID'];group[key,r['QuestionID']].append(r)
            references={norm(r['original passage']),norm(r['sentence1'])}; assert all(references)
            if references & seen:blocked.add(key)
            local.update(references)
        accepted=[];c=Counter()
        for (pid,qid),rs in group.items():
            if pid in blocked:c['crosssplit_passage_overlap']+=1;continue
            rs=sorted(rs,key=lambda x:x['PassageEditID'])
            if [r['PassageEditID'] for r in rs]!=[0,1,2,3]:c['incomplete']+=1;continue
            q=[norm(r['sentence2']) for r in rs]
            p=[norm(r['sentence1']) for r in rs]
            cue={norm(r['original cue']) for r in rs}
            target=[r['label'].upper().strip() for r in rs]
            if len(set(q))!=1 or len(set(p))!=4 or len(cue)!=1:continue
            if not (all(y in LABEL for y in target) and target[0] in B and target[1]==target[0] and {target[0],target[2]}==B):continue
            ctext=next(iter(cue))
            if not ctext or not all(re.search(r'(?<!\w)'+re.escape(ctext)+r'(?!\w)',p[i]) for i in (0,2)):continue
            if min(map(lambda x:len(tokens(x)),p))<12 or max(map(lambda x:len(tokens(x)),p))>230 or not 3<=len(tokens(q[0]))<=60:
                c['length_excluded']+=1;continue
            accepted.append((pid,qid,q[0],p,tuple(LABEL[y] for y in target)))
            c['original_'+target[0]]+=1
            c['any_unknown']+=int(2 in {LABEL[y] for y in target})
            c['number_in_question']+=bool(re.search(r'\d',q[0]))
        seen.update(local);allgroups[split]=accepted
        summary[split]=dict(c,groups=len(accepted),roots=len({z[0] for z in accepted}),seal=sha256(json.dumps(accepted,separators=(',',':')).encode()).hexdigest())
    tr,te=summary['train'],summary['test']
    admit=tr['groups']>=120 and te['groups']>=50 and min(te.get('original_NO',0),te.get('original_YES',0))>=20
    return dict(revision=REV,admitted=admit,summary=summary),allgroups
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,choices=(1,),required=True)
 a=p.parse_args();atomic(a.out,scope(a.root)[0])
