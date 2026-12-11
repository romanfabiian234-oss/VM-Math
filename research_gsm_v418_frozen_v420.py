"""Frozen evaluation of V418 only; V416 and its original V417 are never run."""
import argparse, collections, hashlib, json
from pathlib import Path

from research_gsm_role_margin_v416 import atomic_json, batch, calc, Net, panels
import torch
from itertools import permutations

def remap(p,o):
    a,b,c,c1,c2=[int(x) for x in (*p,*o)]
    if c1 in (0,2):
        a,b=sorted((a,b))
    return (a,b,c,c1,c2)

def correctness(plan,gold,nums,want):
    a,b,c,x,y=plan
    z=calc(nums[a],x,nums[b])
    return [int(plan==tuple(gold)),int(z is not None and calc(z,y,nums[c])==want)]

def predict(net,rows,v,punct):
    greed=[]; constrained=[]
    net.eval()
    with torch.inference_mode():
        for i in range(0,len(rows),32):
            x,p,ok,truth,nums,ans=batch(rows,v,range(i,min(len(rows),i+32)),punct)
            ptr,op=net(x,p,ok)
            for j,ns in enumerate(nums):
                o=op[j].argmax(1).tolist()
                truth_j=truth[j].tolist()
                raw=ptr[j].argmax(1).tolist()
                unique=max(permutations(range(len(ns)),3),key=lambda p:sum(float(ptr[j,k,h]) for k,h in enumerate(p)))
                greed.append(correctness(remap(raw,o),truth_j,ns,ans[j]))
                constrained.append(correctness(remap(unique,o),truth_j,ns,ans[j]))
    return greed,constrained

def fit_receipt(a):
    (train,dev,held),v=panels(a.train,a.test)
    bundle=Path(a.bundle)
    fit=json.loads((bundle/'train-result.json').read_text())
    if (fit['vocab']!=v or not fit['time_cap_hit'] or len(held)!=66 or len(train)!=312 or len(dev)!=36
        or len(fit['seeds'])!=2 or [r['seed'] for r in fit['seeds']]!=[37,83]
        or [r['steps'] for r in fit['seeds']]!=[6500,3566]):
        raise ValueError('V418 receipt mismatch')
    majority=collections.Counter(x[1] for x in train).most_common(1)[0][0]
    rec={'route':'compare_frozen','test_size':len(held),'data_use':'official_held_strict_previously_exposed_source_diagnostic',
         'majority':[correctness(majority,y,ns,a) for _,y,ns,a in held],'rows':[]}
    for r in fit['seeds']:
        seed=r['seed']
        for arm in range(2):
            p=bundle/'checkpoints'/f'seed-{seed}-arm-{arm}-best.pt'
            m=Net(len(v)+2);m.load_state_dict(torch.load(p,map_location='cpu',weights_only=True),strict=True)
            g,c=predict(m,held,v,False)
            _,P=predict(m,held,v,True)
            rec['rows'].append(dict(seed=seed,arm=arm,trained=r['steps'],select_step=r['best_development'][arm][1],
                  checkpoint_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),greedy=g,unique=c,unique_punct=P))
    atomic_json(a.out,rec)

def paired(a,b):
    if len(a)!=len(b):raise ValueError('misaligned rows')
    return [dict(gain=sum(y[k]>x[k] for x,y in zip(a,b)),loss=sum(y[k]<x[k] for x,y in zip(a,b)),
                 retained_both=sum(x[k]==y[k]==1 for x,y in zip(a,b))) for k in range(2)]

def stats(a):
    src=json.loads(Path(a.receipt).read_text());n=src['test_size']
    if src['route']!='compare_frozen' or n!=66 or len(src['rows'])!=4:
        raise ValueError('unexpected frozen receipt')
    totals=lambda x:[sum(a[i] for a in x) for i in range(2)]
    rows=src['rows']; results=[]
    for s in (37,83):
        b,t=[r for r in rows if r['seed']==s]
        if (b['arm'],t['arm'])!=(0,1) or b['trained']!=t['trained']:raise ValueError('unmatched arms')
        results.append(dict(seed=s,steps=b['trained'],checkpoint_steps=[b['select_step'],t['select_step']],
              plain_to_contrast_unique=paired(b['unique'],t['unique']),
              arms=[dict(arm=r['arm'],greedy=totals(r['greedy']),unique=totals(r['unique']),
                    after_punctuation=totals(r['unique_punct']),greedy_to_unique=paired(r['greedy'],r['unique']),
                    punctuation_delta=paired(r['unique'],r['unique_punct'])) for r in (b,t)]))
    atomic_json(a.out,dict(route='frozen_diagnostic_only',test_size=n,results=results,majority=totals(src['majority']),
              units=['exact_plan','exact_answer'],adoption=False,
              limitation='one full seed and one time-capped seed; previously studied source; no training in this evaluation'))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,required=True)
    p.add_argument('--stage',choices=['fit_receipt','stats'],required=True)
    for key in ('train','test','bundle','receipt','out'):
        p.add_argument('--'+key)
    a=p.parse_args()
    torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    {'fit_receipt':fit_receipt,'stats':stats}[a.stage](a)
if __name__=='__main__':main()
