"""Audit only structured public author data; never execute code from datasets."""
import argparse,json,re
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from experiment_queue import atomic
REV='0caf921a06a03dde51fa738a2a8b3106d25b74d8'
PINS={
'generated_adversarial_examples':'d3c5618afb5d7722fd7d5c489a2be9a0d35912839308a4304e81b6c1a4fd3951',
'gsm8k':'6f28265f8417ca48cc267916e31caf188056ae23a9a7497ae49ed5351599d0c7',
'multiArith':'1eeaa086827d7e12c73bc0e2298e61838a9e99b65eef3e78014d45efd8cf38fa'}
def norm(x):return ' '.join(x.casefold().split())
PAT=re.compile(r'(?<![\w.,+\-])(?:0|[1-9]\d{0,8})(?!\w|[.,]\d)')
def signature(s):
 s=norm(s); spans=list(PAT.finditer(s)); masked=PAT.sub('<number>',s)
 if any(c.isdecimal() for c in masked):return None,()
 return masked,tuple(int(x[0]) for x in spans)
def readints(value):
 if type(value) is int:return value
 if isinstance(value,str) and re.fullmatch(r'-?(?:0|[1-9]\d{0,10})',value.strip()):return int(value)
 return None
def build(root,category="M1"):
 p={}
 for k,h in PINS.items():
    x=(root/(k+'.json')).read_bytes();assert sha256(x).hexdigest()==h;p[k]=json.loads(x)
 originals={str(x['index']):x for x in p['multiArith']}
 assert len(originals)==len(p['multiArith'])
 known={norm(x['question']) for x in p['gsm8k']}
 counts=Counter();seen=set();audit=[]
 for z in p['generated_adversarial_examples'].values():
    counts['roots']+=1
    key=z['orig_index'];q,answer=z['Originals'];src=originals.get(key)
    if not src or norm(src['question'])!=norm(q) or readints(src['final_ans'])!=readints(answer):continue
    counts['exact_author_base']+=1
    if norm(q) in seen or norm(q) in known:continue
    seen.add(norm(q));a0=readints(answer); sig,nums=signature(q)
    if sig is None or not 2<=len(nums)<=8 or a0 is None:continue
    counts['strict_slot_roots']+=1
    variants=defaultdict(set)
    for row in z[category]:
        if len(row)!=2:continue
        text,a=row;s,n=signature(text);y=readints(a)
        if s!=sig or len(n)!=len(nums) or y is None:continue
        d=[i for i,(x,b) in enumerate(zip(nums,n)) if x!=b]
        if len(d)!=1:continue
        idx=d[0];variants[(idx,n[idx])].add(y)
    good=[];slopes=defaultdict(set)
    for (i,n),ys in variants.items():
        if len(ys)!=1:counts['conflicting_edit']+=1;continue
        y=next(iter(ys));counts['unique_edits']+=1
        if y==a0:counts['unchanged_answer']+=1;continue
        counts['changed_answer']+=1
        div=n-nums[i]
        if (y-a0)%div==0:slopes[i].add((y-a0)//div)
        good.append((i,n,y))
    if len(good)>=3:
       counts['paired_roots']+=1
       counts['multiple_integer_slopes_same_slot']+=any(len(v)>1 for v in slopes.values())
       audit.append((key,len(nums),tuple(sorted(good))))
 return dict(counts=dict(counts),admitted=counts['paired_roots']>=24,groups_sha=sha256(json.dumps(audit,separators=(',',':')).encode()).hexdigest(),revision=REV)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',type=int,required=True,choices=(1,))
 a=p.parse_args();atomic(a.out,build(a.root))
