"""Verify when linear terms trace to exact physical variable and amount spans."""
import argparse,json,re
from pathlib import Path
from hashlib import sha256
from collections import Counter
from audit_nl4opt_bound_scope_v246 import build,lex,norm,Y,PINS
from experiment_queue import atomic,read
def audit(root, prior):
    scope,groups=build(root);assert scope==read(prior)
    stats={}; eligible={}
    for mode,hash in PINS.items():
        f=(root/(mode+'.jsonl')).read_bytes();assert sha256(f).hexdigest()==hash
        docs={}
        for ln in f.splitlines():docs.update(json.loads(ln))
        c=Counter();ready=[]
        for key,_,rows in groups[mode]:
            doc=docs[key];text=doc['document'];tokens=lex(text);terms=[]
            params=[];variables=[]
            mapping={norm(a):norm(b) for a,b in doc['var_mention_to_first_var'].items()}
            for sp in doc['spans']:
                if not all(k in sp for k in ('text','start','end','label')):continue
                a,b,n=sp['start'],sp['end'],norm(sp['text'])
                if norm(text[a:b])!=n:continue
                if sp['label']=='PARAM' and re.fullmatch(r'[1-9]\d*',n):params.append((a,b,n))
                if sp['label']=='VAR' and n in mapping:variables.append((a,b,mapping[n]))
            for i,y,l,r,phrase,kind in rows:
                if kind!='linear':continue
                c['linear']+=1
                potential=[q for q in doc['const_declarations'] if q['type']=='linear' and Y.get(q['operator'])==y and norm(q['direction'])==phrase and norm(q['limit'])==norm(tokens[i][0])]
                if len(potential)!=1:continue
                m=potential[0].get('terms')
                if not isinstance(m,dict) or len(m)!=2:continue
                xs=[(norm(k),norm(v)) for k,v in m.items() if isinstance(k,str) and isinstance(v,str)]
                if len(xs)!=2 or len({v for _,v in xs})!=2 or any(not re.fullmatch(r'[1-9]\d*',v) for _,v in xs):continue
                c['distinct_positive_coeff']+=1
                links=[]
                for name,value in xs:
                    anchors=[(a,b) for a,b,n in params if n==value]
                    if len(anchors)!=1:break
                    a,b=anchors[0]
                    candidates=[(s,e,var) for s,e,var in variables if min(abs(e-a),abs(s-b))<=40
                               and not re.search(r'[.;!?]',text[min(s,a):max(b,e)])]
                    centers={z for _,_,z in candidates}
                    if centers!={mapping.get(name,name)}:break
                    s,e,_=min(candidates,key=lambda z:min(abs(z[1]-a),abs(z[0]-b)))
                    links.append((s,e,a,b))
                if len(links)!=2:continue
                ready.append((key,i,y,links))
                c[f'direction_{y}']+=1
        eligible[mode]=ready
        stats[mode]=dict(c,strict=len(ready),docs=len({z[0] for z in ready}),seal=sha256(json.dumps(ready,separators=(',',':')).encode()).hexdigest())
    gate=stats['train']['strict']>=40 and stats['test']['strict']>=30 and all(stats['test'].get(f'direction_{i}',0)>=10 for i in (0,1))
    return dict(admitted=gate,stats=stats)
if __name__=='__main__':
 p=argparse.ArgumentParser()
 for k in ('root','scope','out'):p.add_argument('--'+k,required=True,type=Path)
 p.add_argument('--threads',choices=[1],type=int,required=True)
 a=p.parse_args();atomic(a.out,audit(a.root,a.scope))
