"""Portable Stack7 reproduction. Standard library checks or a fresh matched fit."""
import argparse,json,hashlib,time,statistics,sys
from itertools import product
from pathlib import Path
import d12xar_stack_data as D
from d12xar_stack_compile import compile_logits

PRIMARY=('joint3','joint4','deep6','deep10')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify(split):
    for s in split:
        seed=s['seed'];main,alt=D.train(seed);sets,stats=D.panels(seed,main,alt)
        assert (D.sha(main),D.sha(alt),D.sha(sets))==(s['paired'],s['alt'],s['evaluation'])
        assert stats==s['stats']
        context=tuple(s['context']);induced=D.recover(main,context);law=D.law(seed)[0]
        assert all(z==D.evaluate(k,law)for k,z in induced.items())and len(induced)==147
        for k,records in sets.items():
            assert all(D.evaluate(x,law)==y for x,y,*_ in records)
            if k in PRIMARY:
                for fn in (D.structure,D.pattern):
                    a={fn(x)for x,*_ in records}
                    b={fn(x)for m in (main,alt)for rows in m.values()for x,y in rows}
                    assert a.isdisjoint(b)
    return True

def _batches(M,net,x):
    return M.np.concatenate([M.predict(net,x[k:k+112]).numpy()for k in range(0,len(x),112)])
def _exact(x,learned):
    stack=[]
    for z in x:
        if z<7:stack.append(z)
        else:
            b=stack.pop();a=stack.pop();stack.append(learned[a,b,z])
    return stack[0]

def replay(split,archives=None):
    import d12xar_stack_model as M
    torch=M.torch;np=M.np
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    results=[]
    for j,s in enumerate(split):
        seed=s['seed'];main,alt=D.train(seed);seq=M.schedule(seed);states={};cost={}
        order=M.ARMS[j:]+M.ARMS[:j]
        for arm in order:
            training=alt if arm=='lifo_unpaired'else main
            net,lr=M.model(arm,seed)
            if archives is None:
                start=time.perf_counter()
                history,steps,tokens=M.fit(net,lr,training,seq)
                wall=time.perf_counter()-start
                assert steps==1296 and tokens==1016064
            else:
                path,record=archives[seed,arm]
                net=M.load(arm,seed,path,record['archive'])
                if M.signature(net,training)!=record['fixture']:raise ValueError('frozen TRAIN signature')
                wall=record['fit_seconds']
            states[arm]=net
            cost[arm]=dict(fit_seconds=wall,parameters=sum(p.numel()for p in net.parameters()))
        panels,_=D.panels(seed,main,alt)
        assert D.sha(panels)==s['evaluation']
        law=D.law(seed)[0]
        panels['primitive']=[((a,b,o),law[o-7][a][b],True,False,False)for a,b,o in product(range(7),range(7),range(7,10))]
        x={k:[r[0]for r in items]for k,items in panels.items()}
        induced=D.recover(main,tuple(s['context']))
        scores={};raw={};certs={}
        for arm in (*M.ARMS,'induction'):
            reads={}
            for k,batch in x.items():
                values=np.array([_exact(t,induced)for t in batch])if arm=='induction'else _batches(M,states[arm],batch)
                raw[arm,k]=values
                pred=values if arm=='induction'else values.argmax(1)
                _,gold,novel,mixed,change=zip(*panels[k],strict=True)
                gold=np.array(gold);hit=gold==pred
                counts=lambda b:[int(sum(hit&b)),int(sum(b))]
                reads[k]=dict(total=len(batch),correct=int(sum(hit)),classes=[counts(gold==i)for i in range(7)],
                              unseen_poly=counts(np.array(novel)),mixed=counts(np.array(mixed)),
                              fifo_change=counts(np.array(change)),nonzero=counts(gold!=s['zero']))
            scores[arm]=reads
            if arm in ('lifo','lifo_unpaired','fifo'):
                compiler,proof=compile_logits(states[arm].table.detach().reshape(147,7).tolist())
                correct=sum(compiler.transition(*p)==v for p,v in induced.items())
                certs[arm]=dict(correct=correct,all_correct=correct==147,
                    safe_operations=proof['safe_soft_operations']if correct==147 else None)
        times={arm:[]for arm in scores}
        for rep in range(5):
            for arm in (*M.ARMS[rep:],*M.ARMS[:rep],'induction'):
                t=time.perf_counter()
                if arm=='induction':batch={k:np.array([_exact(q,induced)for q in x[k]])for k in PRIMARY}
                else:batch={k:_batches(M,states[arm],x[k])for k in PRIMARY}
                times[arm].append(time.perf_counter()-t)
                assert all(np.array_equal(v,raw[arm,k])for k,v in batch.items())
        for arm,durations in times.items():cost.setdefault(arm,{})['batch112_seconds']=statistics.median(durations)
        results.append(dict(seed=seed,metrics=scores,cost=cost,compiled=certs))
    return results

def main():
    p=argparse.ArgumentParser();p.add_argument('--fit',action='store_true');a=p.parse_args()
    if not __debug__:raise RuntimeError('run without -O')
    root=Path(__file__).resolve().parent
    data=json.loads((root/'summary.json').read_bytes())
    for name,digest in data['modules'].items():
        if sha(root/name)!=digest:raise ValueError('file digest '+name)
    verify(data['split'])
    if not a.fit:print('Synthetic splits and 3 x 147 deterministic recoveries verified. No fit run.');return
    results=replay(data['split'])
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
