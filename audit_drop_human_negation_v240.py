"""Original author gold join and explicit negation-switch eligibility only."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from experiment_queue import atomic
SRC='e2b87316ba7b30093bc9ffbc340e6550cab79f67'
HASH='ea1cfd038e38f8f300675b3680fe7d33793343afd2044b15e80449c80e84049e'
DROP='39d2278a29fd729de301b111a45f434c24834f40df8f4ff116d864589e3249d6'
NEG={'not','no','never','neither','nor','none','without','except','excluding'}
def text(x):return ' '.join(x.casefold().split())
def toks(x):return re.findall(r"[\w]+(?:'\w+)?|[^\w\s]",text(x))
def labels(r):
 def num(x):
    n=x.get('number','')
    return int(n) if isinstance(n,str) and re.fullmatch(r'(0|[1-9][0-9]{0,10})',n) and not x.get('spans') and not any(x.get('date',{}).values()) else None
 primary=num(r['answer'])
 if primary is None or any(num(x)!=primary for x in r.get('validated_answers',[])):return None
 return primary
def build(a,b):
 ba=a.read_bytes();assert sha256(ba).hexdigest()==HASH and sha256(b.read_bytes()).hexdigest()==DROP
 cs=json.loads(ba)
 with ZipFile(b) as z:
    dev=json.loads(z.read('drop_dataset/drop_dataset_dev.json'))
 lookup=defaultdict(list)
 for p in dev.values():
    t=text(p['passage'])
    for r in p['qa_pairs']:lookup[t,text(r['question'])].append(labels(r))
 cc=Counter();g=set();found=[]
 for id,p in cs.items():
    t=text(p['passage'])
    for r in p['qa_pairs']:
        cc['edited_total']+=1
        original=r.get('original_question')
        if not isinstance(original,str) or not original.strip():continue
        old=lookup[t,text(original)]
        if not old:continue
        cc['exact_original_question']+=1
        new=labels(r)
        if new is None or any(x is None or x!=old[0] for x in old):continue
        cc['numeric_both']+=1
        if new==old[0]:continue
        cc['numeric_changed']+=1
        x,y=toks(original),toks(r['question'])
        mx=[w for w in x if w in NEG or w.endswith("n't")]
        my=[w for w in y if w in NEG or w.endswith("n't")]
        if not (mx or my):continue
        cc['negation_mentions']+=1
        def strip(p):return [v for v in p if v not in NEG and not v.endswith("n't")]
        if strip(x)!=strip(y) or mx==my:continue
        g.add(id);found.append((id,r['query_id'],old[0],new));cc['strict_negation']+=1
 return dict(revision=SRC,counts=dict(cc),strict_passages=len(g),admitted=len(found)>=24 and len(g)>=12,
             seal=sha256(json.dumps(found,separators=(',',':')).encode()).hexdigest())
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('contrast','drop','out'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--threads',type=int,choices=(1,),required=True)
 z=p.parse_args();atomic(z.out,build(z.contrast,z.drop))
