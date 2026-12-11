"""Fixed residual lexical test over scope types; external source, grouped by operator strings."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import re
from pathlib import Path
import numpy as np
from experiment_queue import atomic
from research_scope_preference_admission_v689 import load

WORD=re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

def clean(row):
    s=row['sentence'].casefold()
    for op in sorted({row['OP1'].casefold(),row['OP2'].casefold()},key=lambda x:(-len(x),x)):
        s=re.sub(r'(?<!\w)'+re.escape(op)+r'(?!\w)',' QMASK ',s)
    return tuple(WORD.findall(s.casefold()))

def features(words):
    n=384
    out=np.zeros(n+2)
    out[-2:]=(min(25,len(words))/25,min(3,words.count('qmask'))/3)
    tags=set(words)-{'qmask'}
    for w in tags:
        h=int.from_bytes(hashlib.blake2b(w.encode(),digest_size=8).digest(),'little')
        out[(h>>1)%n]+=1 if h&1 else -1
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    rows,votes,*_=load(a.source)
    keys=sorted(rows,key=int);R=[rows[k] for k in keys]
    y=np.array([r['gold_scope_label']=='surface' for r in R],dtype=int)
    words=[clean(r) for r in R];X=np.vstack([features(w) for w in words])
    held=defaultdict(list)
    for i,r in enumerate(R):
        held[tuple(sorted((r['OP1'].casefold(),r['OP2'].casefold())))].append(i)
    ident=[(r['OP1_type'],r['OP2_type']) for r in R]
    totals=defaultdict(Counter);cohorts=[]
    for matched in held.values():
        s=set(matched);denials={words[i] for i in s}
        train=np.array([i for i in range(len(R)) if i not in s and words[i] not in denials],dtype=int)
        b=np.array(matched)
        assert not set(words[i] for i in train)&denials
        cnt=defaultdict(Counter)
        for i in train:
            cnt[ident[i]][y[i]]+=1
        probs=np.array([float(Fraction(cnt[t][1]+2,cnt[t].total()+4)) for t in ident])
        offsets=np.log(probs/(1-probs))
        x=X[train];h=X[b]
        xa=np.c_[np.ones(len(x)),x];hb=np.c_[np.ones(len(h)),h]
        w=np.zeros(xa.shape[1])
        for _ in range(80):
            z=np.clip(offsets[train]+xa@w,-25,25)
            w-=.8*((xa.T@(1/(1+np.exp(-z))-y[train]))/len(train)+.03*w)
        calibrated=offsets[b]+hb@w
        pred=[probs[b]>=.5,calibrated>=0]
        d=np.zeros(2)
        for arm,picks in enumerate(pred):
            nm=('type_only','type_plus_masked_words')[arm]
            A=totals[nm];A['correct']+=int((picks==y[b]).sum());A['n']+=len(b)
            d[arm]=int((picks==y[b]).sum())
            for j,pick in zip(b,picks):
                vote=votes[keys[j]]
                A['matched_votes']+=vote['surface' if pick else 'inverse']
                A['total_votes']+=vote.total()
            P=probs[b] if arm==0 else 1/(1+np.exp(-np.clip(calibrated,-25,25)))
            A['sum_squared_error']+=float(np.square(P-y[b]).sum())
        cohorts.append((len(b),int(d[1]-d[0]),len(R)-len(s)-len(train)))
    rng=np.random.default_rng(690)
    z=np.array(cohorts)
    indices=rng.integers(len(z),size=(2000,len(z)))
    resampled=z[indices].sum(axis=1)
    interval=[float(x) for x in np.quantile(resampled[:,1]/resampled[:,0],[.025,.975])]
    atomic(a.out,dict(route='grouped_scope_residual_held',rows=len(R),operator_pair_groups=len(held),
        template_duplicate_training_exclusions=int(z[:,2].sum()),arms=totals,paired_cluster_bootstrap_95=interval,
        setup='Leave unordered literal operator pair out, also exclude identical operator-masked train wording. Fixed 384-bin hashed word residual logistic fit per fold; fixed L2 0.03 and 80 steps. Descriptive paired cluster bootstrap, not independent replication or entailment. No tuning on held folds.'))
if __name__=='__main__':
    main()
