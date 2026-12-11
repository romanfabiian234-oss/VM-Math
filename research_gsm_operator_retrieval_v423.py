"""Compare simple TRAIN-only retrieval priors on two-step operator pairs."""
import argparse, collections, math
from pathlib import Path
import numpy as np
from research_gsm_role_margin_v416 import atomic_json,panels

def prompt(txt,mode):
    if mode=='full':return txt
    # Last sentence; don't use a punctuation-only suffix.
    terminal=[i for i,c in enumerate(txt[:-1]) if c in {'!','?','.'}]
    q=txt[terminal[-1]+1:] if terminal else txt
    return q if len(q)>=4 else txt

def grams(txt):
    x=[('u',a) for a in txt]+[('b',a,b) for a,b in zip(txt,txt[1:])]
    return collections.Counter(x)

def matrices(train, query, mode):
    ct=[grams(prompt(x[0],mode)) for x in train]
    df=collections.Counter(k for s in ct for k in s)
    vocab={k:i for i,(k,n) in enumerate((k,n) for k,n in df.items() if n>=2)}
    weights=np.array([math.log((1+len(train))/(1+df[k]))+1 for k in vocab])
    def matrix(rows):
        M=np.zeros((len(rows),len(vocab)))
        for i,row in enumerate(rows):
            for k,n in row.items():
                if k in vocab:M[i,vocab[k]]=1+math.log(n)
        M*=weights
        norm=np.linalg.norm(M,axis=1)
        M/=np.where(norm>0,norm,1)[:,None]
        return M
    return matrix([grams(prompt(x[0],mode)) for x in query]) @ matrix(ct).T

def pair(rows):
    return [tuple(x[1][3:]) for x in rows]

def preds(train,query,mode):
    sim=matrices(train,query,mode)
    ranks=np.argsort(-sim,axis=-1,kind='stable')
    yy=pair(train)
    def predict(k):
        out=[]
        for z in range(len(query)):
            vote=collections.Counter()
            for i in ranks[z,:k]:
                vote[yy[i]]+=sim[z,i]+1e-6
            out.append(vote.most_common(1)[0][0])
        return out
    return predict

def measure(pred, rows, majority):
    gold=pair(rows)
    return dict(n=len(gold),exact=sum(p==g for p,g in zip(pred,gold)),
        first=sum(p[0]==g[0] for p,g in zip(pred,gold)),second=sum(p[1]==g[1] for p,g in zip(pred,gold)),
        nonmajority_n=sum(g!=majority for g in gold),nonmajority_correct=sum(p==g!=majority for p,g in zip(pred,gold)),
        unique_predictions=len(set(pred)))

def main():
    p=argparse.ArgumentParser()
    for x in ('train','test','out'):p.add_argument('--'+x,required=True)
    p.add_argument('--threads',type=int,required=True)
    a=p.parse_args()
    (train,dev,held),_=panels(a.train,a.test)
    majority=collections.Counter(pair(train)).most_common(1)[0][0]
    choices={}
    for mode in ('full','goal'):
        d=preds(train,dev,mode)
        candidates={k:measure(d(k),dev,majority) for k in (1,3,5,9,15,25)}
        k=max(candidates,key=lambda i:(candidates[i]['exact'],candidates[i]['nonmajority_correct'],-i))
        h=preds(train,held,mode)(k)
        choices[mode]=dict(k=k,development=candidates[k],test=measure(h,held,majority))
    atomic_json(a.out,dict(route='retrieval_diagnostic',train=len(train),modes=choices,
              majority_dev=measure([majority]*len(dev),dev,majority),
              majority_test=measure([majority]*len(held),held,majority)))
if __name__=='__main__':main()
