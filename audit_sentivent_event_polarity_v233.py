"""Source-anchored eligibility only: separate polarity from modality."""
import argparse,json,re
from pathlib import Path
from collections import Counter
from hashlib import sha256
from experiment_queue import atomic
REV='6a9e8f9fc11ba7db3d8dffe3e5df9e7b062e6441'
PINS=dict(train='9d71b0cda670166ac825b7db01dda063930274ff8cbe134c0ec7a63792064975',
          validation='a2117834aba0b038b6dd0c814d0749e32bce99ffe985676fa0973d025d2f431d',
          test='97186d56da6121ea8855674b37df9fbc68fba802c6ac437f642d705df20330bf')
def normalized(tokens):
 return tuple(re.sub(r'\d+','<num>',t.casefold()) for t in tokens)
def build(root):
 counts={}; used=set(); docs={}; seals={}
 for split,digest in PINS.items():
    raw=(root/(split+'.jsonl')).read_bytes();assert sha256(raw).hexdigest()==digest
    c=Counter(); sent_ids=set(); docs[split]=set(); restricted=[]
    for line in raw.splitlines():
        row=json.loads(line)
        assert row['split']==split and row['id'] not in sent_ids
        sent_ids.add(row['id']); docs[split].add(re.sub(r'_s\d+$','',row['id']))
        t=row['tokens']; tok=normalized(t)
        c['sentences']+=1
        if not 4<=len(t)<=96:continue
        if tok in used:
            c['duplicate_normalized']+=1;continue
        used.add(tok)
        events={}
        for e in row['annotations']:
            if e['kind']!='event':continue
            if type(e['negated']) is not bool or type(e['modality']) is not bool:
                c['unknown_boolean']+=1;continue
            s=e['span']; ii=tuple(s['tokens']); ch=s['chars']
            if not ii or ii!=tuple(range(ii[0],ii[-1]+1)) or ii[0]<0 or ii[-1]>=len(t) or s['discontinuous'] or len(ch)!=1:
                c['non_contiguous_or_invalid']+=1;continue
            start,stop=ch[0]
            if not 0<=start<stop<=len(row['text']) or row['text'][start:stop]!=e['text']:
                c['offset_disagreement']+=1;continue
            code={(False,False):'asserted',(True,False):'denied',(False,True):'modal_not_negated',(True,True):'modal_negated'}[e['negated'],e['modality']]
            events.setdefault(ii,set()).add(code)
        exact=[(ii,next(iter(v))) for ii,v in events.items() if len(v)==1]
        c['conflicting_span']+=len(events)-len(exact)
        for ii,k in exact:c[k]+=1
        visible={k for ii,k in exact}
        for k in ('denied','modal_not_negated'):
            if {'asserted',k}<=visible:c['paired_'+k]+=1
        if exact:restricted.append((row['id'],tok,exact))
    counts[split]=dict(c,documents=len(docs[split])); seals[split]=sha256(json.dumps(restricted,separators=(',',':')).encode()).hexdigest()
 intersections={a+'__'+b:len(x&y) for i,(a,x) in enumerate(docs.items()) for b,y in list(docs.items())[i+1:]}
 tr,ts=counts['train'],counts['test']
 gate=(not any(intersections.values()) and all(tr.get(k,0)>=50 and ts.get(k,0)>=20 for k in ('asserted','denied','modal_not_negated'))
       and all(ts.get('paired_'+k,0)>=12 for k in ('denied','modal_not_negated')))
 return dict(revision=REV,counts=counts,seals=seals,document_overlap=intersections,admitted=gate)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
 p.add_argument('--threads',required=True,type=int,choices=(1,))
 a=p.parse_args();atomic(a.out,build(a.root))
