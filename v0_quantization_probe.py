"""Post-training storage experiment; inference still uses original float kernels."""
import json
from pathlib import Path
from random import Random
from time import process_time

import numpy as np

from challenge import PANEL
from tasks import SPLITS,panel,oracle
from vmmath import OPS,START,execute,features,load_model,parse,predict


def quantize(params,bits,channels):
    data={}
    restored={}
    for k,m in params.items():
        if m.ndim==1:
            data[k]=m
            restored[k]=m.copy()
            continue
        bound=127 if bits==8 else 7
        factor=np.max(np.abs(m),axis=0 if channels else None,keepdims=True)/np.float32(bound)
        factor=np.where(factor>0,factor,np.float32(1))
        codes=np.clip(np.rint(m/factor),-bound,bound).astype(np.int8).flatten()
        data[k+'_factor']=factor
        if bits==8:
            data[k]=codes
            decoded=data[k].copy()
        else:
            n=len(codes)
            packed=(codes.astype(np.int16)+bound).astype(np.uint8)
            if n%2:
                packed=np.append(packed,np.uint8(0))
            data[k]=packed[::2]|(packed[1::2]<<4)
            decoded=np.empty(2*len(data[k]),dtype=np.int8)
            decoded[::2]=(data[k]&15).astype(np.int8)-bound
            decoded[1::2]=(data[k]>>4).astype(np.int8)-bound
            decoded=decoded[:n]
        if not np.array_equal(codes,decoded):
            raise AssertionError('packed storage changed an integer code')
        restored[k]=decoded.reshape(m.shape).astype(np.float32)*factor
    return restored,sum(v.nbytes for v in data.values())


NEW = (("add a tally adjustment of {n}","include {n} in the running count"),
       ("remove {n} from what is there","the present figure less {n}"),
       ("from {n} take away the running value","use {n} as the minuend against the value"),
       ("scale the tally by {n}","apply {n} as a factor to what we have"),
       ("let {n} be the divisor of the figure","split the count into {n} equal portions"),
       ("make the tally the divisor of {n}","with {n} as numerator form the quotient over the value"))


def fresh():
    rng=Random(907322)
    rows=[]
    while len(rows)<240:
        steps=(2,4,6)[len(rows)%3]
        z=rng.randrange(-100,101)
        labels=tuple(rng.randrange(6) for _ in range(steps))
        values=tuple(rng.randrange(-29,30) or 1 for _ in labels)
        try:
            a=str(oracle(z,labels,values))
        except ZeroDivisionError:
            continue
        words=[rng.choice(NEW[j]).format(n=n) for j,n in zip(labels,values)]
        rows.append(("Start at "+str(z)+"; "+"; ".join(words),labels,a))
    return rows


def freeze(meta):
    panels={}
    for name in list(SPLITS)[1:]:
        rows=list(panel(name))
        panels[name]=[(r.prompt,r.labels,r.answer) for r in rows]
    panels['handwritten_structured']=[
        (t,y,str(oracle(int(START.fullmatch(t.split(";")[0])[1]),y,vs))) for t,y,vs in PANEL]
    panels["fresh_structured_2_4_6"]=fresh()
    vals={}
    for name,rows in panels.items():
        valid,parsed,refused=[],[],0
        for row in rows:
            try:
                q=parse(row[0])
            except ValueError:
                refused+=1
                continue
            parsed.append(q)
            valid.append(row)
        x=np.stack([features(z,meta['style']) for _,cs in parsed for z,_ in cs])
        vals[name]=(valid,parsed,x,refused)
    return vals


def evaluate(p,meta,panels):
    result={}
    signatures={}
    for k,(rows,parsed,x,refused) in panels.items():
        pred=predict(p,x,meta['depth'])[0]
        j=0
        answers=[]
        programs=[]
        for (_,want,ans),(a,cs) in zip(rows,parsed,strict=True):
            labels=tuple(pred[j:j+len(cs)])
            programs.append(labels)
            j+=len(cs)
            try:
                v=str(execute(a,[(OPS[i],f[1]) for i,f in zip(labels,cs)]))
            except ZeroDivisionError:
                v=None
            answers.append(v==ans)
        result[k]=dict(correct=sum(answers),cases=len(rows)+refused,refused=refused,
                       correct_program=sum(tuple(y)==w for (_,y,_),w in zip(rows,programs)))
        signatures[k]=(programs,answers)
    return result,signatures


def run():
    start=process_time()
    result={}
    for name in ('bag','ordered','recurrent','expanded'):
        p,meta=load_model(Path('checkpoints')/(name+'.npz'))
        panels=freeze(meta)
        score,reference=evaluate(p,meta,panels)
        result[name]={'float32':{'bytes':sum(v.nbytes for v in p.values()),'panels':score}}
        for tag,bits,channels in (('int8_tensor',8,False),('int8_channel',8,True),
                                  ('int4_tensor',4,False),('int4_channel',4,True)):
            q,size=quantize(p,bits,channels)
            outcomes,signatures=evaluate(q,meta,panels)
            for k,r in outcomes.items():
                a,ar=reference[k]
                b,br=signatures[k]
                r['programs_changed']=sum(x!=y for x,y in zip(a,b))
                r['lost_correct']=sum(x and not y for x,y in zip(ar,br))
                r['gained_correct']=sum(y and not x for x,y in zip(ar,br))
            result[name][tag]={'bytes':size,'panels':outcomes}
    return dict(numpy=np.__version__,variants=result,cpu_seconds=process_time()-start)


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
