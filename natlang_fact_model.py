"""From-scratch signed fact scorer, trained only on independent synthetic phrasing."""
import argparse
from collections import Counter
from hashlib import blake2s
import json
from pathlib import Path
import random
import resource
from time import perf_counter,process_time

import numpy as np

from natlang_atoms import ATTRIBUTES,STOP,candidates,panel,tokens
from train import atomic_npz

DIM=160
A=('red','blue','cold','round','rough','young','kind','green','furry','smart','huge','tiny')
TRAIN_NAMES=('Amel','Boran','Cesta','Daven','Eland','Faris','Garen','Hetha','Irven')
TEST_NAMES=('Jora','Kelm','Levi','Milan','Nora','Orin','Pola','Revan','Teya')
NEG={'not',"isn't","aren't",'neither','nor','never'}
CUT={'.',';','!','?','but','however','whereas','while'}
DEFER={'maybe','may','might','appears','seems','claimed','said','supposedly','whether','think','believe'}


def fixtures(seed,size,group):
    r=random.Random(seed)
    for i in range(size):
        x,y=r.sample(TRAIN_NAMES if group=='train' else TEST_NAMES,2)
        a,b,c=r.sample(A,3)
        u=x.lower()
        v=y.lower()
        typ=i%7
        if group=='far':
            if typ==0:t=f'{x} happens to be {a}; {y}, in contrast, is {b}.'; g={(u,a,True),(v,b,True)}
            elif typ==1:t=f'{x} never became {a}, but {y} now is {a}.'; g={(u,a,False),(v,a,True)}
            elif typ==2:t=f'It would be wrong to call {y} {b}; {x} really is {a}.'; g={(v,b,False),(u,a,True)}
            elif typ==3:t=f'{y} may be {a}, but {x} is definitely {b}.'; g={(u,b,True)}
            elif typ==4:t=f'{x} and, separately, {y} are {a} and {b}.'; g={(u,a,True),(u,b,True),(v,a,True),(v,b,True)}
            elif typ==5:t=f'Compared to {y}, {x} is genuinely {c}, not {b}.'; g={(u,c,True),(u,b,False)}
            else:t=f'{y} might be {a}, might be {b}; no final statement was made.'; g=set()
        else:
            pref='' if group=='train' else 'Right now, '
            if typ==0:t=f'{pref}{x} is {a} and {b}. {y} is {c}.';g={(u,a,True),(u,b,True),(v,c,True)}
            elif typ==1:t=f'{pref}{x} is not {a} but is {b}. {y} is {a}.';g={(u,a,False),(u,b,True),(v,a,True)}
            elif typ==2:t=f'{pref}{x} is not {a}; {y} is not {b}.';g={(u,a,False),(v,b,False)}
            elif typ==3:t=f'{pref}{x} may be {a}, but {y} is {b}.';g={(v,b,True)}
            elif typ==4:t=f'{pref}{x} and {y} are both {a} and {b}.';g={(u,a,True),(u,b,True),(v,a,True),(v,b,True)}
            elif typ==5:t=f'{pref}{x}, unlike {y}, is {a} but not {b}.';g={(u,a,True),(u,b,False)}
            else:t=f'{pref}{y} seems {a} and {x} may be {b}.';g=set()
        yield t,g


def vector(text,pair,mode):
    tok=tokens(text)
    name,pred=pair
    w=[]
    for t in tok:
        l=t.lower()
        if l==name:w.append('FOCUS_ENTITY')
        elif l==pred:w.append('FOCUS_ATTR')
        elif l in ATTRIBUTES:w.append('OTHER_ATTR')
        elif t[:1].isupper() and l not in STOP:w.append('OTHER_ENTITY')
        else:w.append(l)
    feature=list(w)
    if mode!='bag':
        for i,k in enumerate(w):
            if k!='FOCUS_ATTR':continue
            p=w[max(0,i-5):i]
            q=w[i+1:i+4]
            feature += [f'before{j}:{x}' for j,x in enumerate(reversed(p),1)]
            feature += [f'after{j}:{x}' for j,x in enumerate(q,1)]
            if mode=='link':
                boundary=max((j for j in range(i) if w[j] in CUT),default=-1)
                source=max((j for j in range(i) if w[j] in ('FOCUS_ENTITY','OTHER_ENTITY')),default=-1)
                local=w[max(boundary,source)+1:i]
                feature += [f'signed:{int(any(t in NEG for t in local))}',
                            f'uncertain:{int(any(t in DEFER for t in local))}',
                            f'source:{w[source] if source!=-1 else "missing"}',
                            f'same_clause:{source>boundary}']
    x=np.zeros(DIM,np.float32)
    for item in feature:
        j=int.from_bytes(blake2s(item.encode(),digest_size=4).digest(),'little')%DIM
        x[j]+=1
    return x


def dataset(rows,mode):
    dx=[]
    dy=[]
    all_candidates=[]
    for sentence,g in rows:
        chosen=candidates(sentence)
        all_candidates.append(chosen)
        for name,pred in chosen:
            dx.append(vector(sentence,(name,pred),mode))
            dy.append(1 if (name,pred,True) in g else 2 if (name,pred,False) in g else 0)
    return np.array(dx),np.array(dy),all_candidates


def fit(rows,mode,seed):
    x,y,_=dataset(rows,mode)
    w=np.random.default_rng(seed).normal(0,.015,(DIM,3)).astype(np.float32)
    begin=perf_counter()
    for _ in range(185):
        z=x@w
        d=np.exp(z-z.max(axis=1,keepdims=True))
        d/=d.sum(axis=1,keepdims=True)
        d[np.arange(len(y)),y]-=1
        w-=.42*(x.T@d/len(y)+.005*w)
    return w,perf_counter()-begin


def assess(original,mats,w):
    x,y,sets=mats
    logits=x@w
    ranks=np.exp(logits-logits.max(axis=1,keepdims=True))
    prob=ranks/ranks.sum(axis=1,keepdims=True)
    label=np.argmax(prob,axis=1)
    r={}
    for cutoff in (0,.80,.95):
        scores=Counter(sentences=len(original),exact_sentences=0,proposed=0,correct=0,incorrect=0,
                       available=0,negative_correct=0,negative_gold=0)
        k=0
        for (_,gold),c in zip(original,sets):
            chosen=set()
            for name,att in c:
                if label[k] and prob[k,label[k]]>=cutoff:
                    chosen.add((name,att,label[k]==1))
                k+=1
            scores['exact_sentences']+=chosen==gold
            scores['available']+=len(gold)
            scores['negative_gold']+=sum(not v for _,_,v in gold)
            scores['proposed']+=len(chosen)
            scores['correct']+=len(chosen&gold)
            scores['negative_correct']+=sum(not v for _,_,v in chosen&gold)
            scores['incorrect']+=len(chosen-gold)
        r[str(cutoff)]=dict(scores)
    return r


def run(source,weights,out):
    t,cpu=perf_counter(),process_time()
    training=list(fixtures(8171412,960,'train'))
    panels={'near':list(fixtures(318136,240,'near')),'far':list(fixtures(812699,240,'far')),
            'external':list(panel(source))}
    result={}
    params={}
    for m in ('bag','local','link'):
        mats={n:dataset(x,m) for n,x in panels.items()}
        for seed in (7,23,47):
            w,tr=fit(training,m,seed)
            k=f'{m}_{seed}'
            params[k]=w
            result[k]=dict(train_wall_s=tr,panels={n:assess(rows,mats[n],w) for n,rows in panels.items()})
    atomic_npz(weights,params)
    out.write_text(json.dumps(dict(results=result,cpu_s=process_time()-cpu,wall_s=perf_counter()-t,
                               peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024),
                               sort_keys=True,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    run(a.source,a.weights,a.out)
