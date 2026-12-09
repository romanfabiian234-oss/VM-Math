"""Conservative exact source span join of authored linear bound declarations."""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
from experiment_queue import atomic
REV='49f1e0d66b7fdcd33305a7f281c2a7c13f5620ea'
PINS=dict(train='120ff6881c723296c458ef34f3840b5f14d174c6c30dd7002711f59e7e262380',dev='6538ce1fe76861f89879672a6c9a02c8f41156952256f3cfde82c2808ba320ee',test='2a4a20a11935aacc99068ee4207d5265f15c0b387d4720c548c196d8ff2fcf5b')
Y={'LESS_OR_EQUAL':0,'GREATER_OR_EQUAL':1}
def norm(s):return ' '.join(s.casefold().split())
def lex(s):return list(re.finditer(r"[a-zA-Z]+(?:['’][a-zA-Z]+)?|\d+(?:[.,]\d+)*|[^\w\s]",s))
def build(root):
 rr={};audit={};seen=set();train_cues=set()
 for split,h in PINS.items():
    src=(root/(split+'.jsonl')).read_bytes();assert sha256(src).hexdigest()==h
    c=Counter(); docs=[]
    for line in src.splitlines():
        z=json.loads(line);assert len(z)==1
        rid,d=next(iter(z.items()));txt=d['document'];txtnorm=norm(txt);c['source_docs']+=1
        if txtnorm in seen:c['duplicate_doc']+=1;continue
        seen.add(txtnorm)
        tok=lex(txt)
        if not 8<=len(tok)<=250:continue
        starts={m.start():i for i,m in enumerate(tok)}
        stops=[m.end() for m in re.finditer(r"[.!?](?=\s+|$)",txt)]
        stops.append(len(txt)+1)
        def sentence(a):return next(i for i,b in enumerate(stops) if a<b)
        areas=defaultdict(list)
        for a in d['spans']:
            if a['label'] not in ('CONST_DIR','LIMIT'):continue
            if not all(k in a for k in ("text","start","end")):c["span_field_missing"]+=1;continue
            s,e=a['start'],a['end']; st=norm(a['text'])
            if norm(txt[s:e])!=st or s not in starts:continue
            if a['label']=='LIMIT' and not re.fullmatch(r'\d+(?:[.,]\d+)*',st):continue
            areas[sentence(s)].append((a['label'],st,s,e))
        records=defaultdict(set)
        for q in d['const_declarations']:
            y=Y.get(q['operator']); limit=q.get('limit')
            if not isinstance(limit,str) or y is None:continue
            direction=norm(q['direction']);limit=norm(limit)
            matched=[]
            for seq in areas.values():
                dd=[p for p in seq if p[0]=='CONST_DIR'];ll=[p for p in seq if p[0]=='LIMIT']
                if len(dd)!=1 or len(ll)!=1 or dd[0][1]!=direction or ll[0][1]!=limit:continue
                matched.append((dd[0],ll[0]))
            if len(matched)!=1:continue
            ds,ls=matched[0]
            start=starts[ds[2]]; limit_i=starts[ls[2]]
            end=start+sum(1 for t in tok[start:] if t.start()<ds[3])
            records[limit_i].add((y,start,end,direction,q['type']))
        selected=[(i,*next(iter(z))) for i,z in sorted(records.items()) if len(z)==1]
        if not selected:continue
        c['prompts']+=len(selected)
        for i,y,u,v,phrase,kind in selected:
            c['direction_'+str(y)]+=1
            c['type_'+kind]+=1
            c['unseen_cue']+=phrase not in train_cues if split!='train' else 0
            if split=='train':train_cues.add(phrase)
        c['mixed_docs']+=len({s[1] for s in selected})==2
        toks=[re.sub(r'^\d[\d.,]*$','<num>',t[0].casefold()) for t in tok]
        docs.append((rid,toks,selected))
    rr[split]=docs
    audit[split]=dict(c,eligible_docs=len(docs),seal=sha256(json.dumps(docs,separators=(',',':')).encode()).hexdigest())
 admit=audit['train'].get('mixed_docs',0)>=40 and audit['test'].get('mixed_docs',0)>=20 and audit['test'].get('prompts',0)>=60
 return dict(revision=REV,splits=audit,admitted=admit),rr
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--threads',required=True,type=int,choices=[1])
 a=p.parse_args();atomic(a.out,build(a.root)[0])
