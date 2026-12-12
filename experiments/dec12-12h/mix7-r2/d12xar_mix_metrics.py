"""Precommitted Mix7 metrics; no training, no model or threshold selection."""
from collections import defaultdict
import numpy as np
import d12xar_mix_data as D
PRIMARY=('joint3','joint4','deep6','deep10')
def metrics(idx,gold,xs,lifo,fifo,width,zero,pairs=False):
    hit=idx==gold
    counts=lambda b:[int(sum(hit&b)),int(sum(b))]
    shapes=defaultdict(list)
    for x,h in zip(xs,hit,strict=True):shapes[D.S.structure(x)].append(h)
    res=dict(total=len(idx),correct=int(sum(hit)),classes=[counts(gold==i)for i in range(7)],
        both_sensitive=counts((gold!=lifo)&(gold!=fifo)),differs_lifo=counts(gold!=lifo),
        differs_fifo=counts(gold!=fifo),nonzero=counts(gold!=zero),widths={str(w):counts(width==w) for w in sorted(set(width))},
        worst_shape=min(sum(map(int,v))/len(v)for v in shapes.values()),shapes=len(shapes))
    if pairs:
        res.update(complete=int(sum(hit[::2]&hit[1::2])),pairs=len(hit)//2,changed=int(sum(idx[::2]!=idx[1::2])))
    return res
def gate(data,policy):
    ours=data['relative']
    direct=ours['primitive']['correct']==294
    per=all(100*ours[k]['correct']>=95*ours[k]['total']for k in PRIMARY)
    classes=all(10*h>=9*n>0 for k in PRIMARY for h,n in ours[k]['classes'])
    parts=[ours[k]['both_sensitive']for k in PRIMARY[2:]]
    both=all(n>=70 for h,n in parts)and sum(10*h-9*n for h,n in parts)>=0
    switches=('switch6','switch10')
    flip=all(100*ours[k]['complete']>=95*ours[k]['pairs']for k in switches)
    neutral=10*ours['neutral3']['complete']>=9*ours['neutral3']['pairs']
    margin={};passed=[]
    for base in D.ARMS[1:]+('induction',):
        for name,tasks,col,den in [('deep',PRIMARY[2:],'correct','total'),('switch',switches,'complete','pairs')]:
            correct=lambda arm:sum(data[arm][k][col]for k in tasks)
            total=sum(ours[k][den]for k in tasks)
            delta=correct('relative')-correct(base)
            margin[base+'_'+name]=[delta,total]
            if base!='induction':
                passed.append(100*delta>=(-2 if base in ('granted','binary')else 20)*total)
    return dict(primitive=direct,per_panel=per,per_class=classes,both=both,switched=flip,neutral=neutral,
         policies=policy['relative']==6,controls=all(passed),margin=margin)

