"""Prospective test of semantic probe symbols vs a factorized action baseline.
Formal controlled syntax only. Same training rows, hidden network, logits,
sample order and auxiliary loss weight. No natural-language claim.
"""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import json,platform
import d12xar_rank_learn as L
R=L.R;S=R.S;E=L.E;torch=L.torch;F=L.F;np=L.np
PLANS=E.plans()
CIDS=torch.tensor([L.LOOKUP[E.key(p)]for p in PLANS])
# 18 local questions: 9 about slot roles and 9 about operator choices.
# Repeated outputs balance schema size; they are not independent evidence.
def action(p):
    i,j,k,u,v=p
    return (i,j,k)*3+(u,)*4+(v,)*5
ACTION=torch.tensor(list(map(action,PLANS)))
ARMS=('direct','frequency','rank','action')
SEEDS=(1811,2129,3571)
def block(p):
    i,j,k,u,v=p
    return (u-({4:1,5:3}.get(v,v)))%4
def trainrows(k):
    return [r for r in R.synthetic()if r[3]<4 and block(r[1])!=k]
def styledev():
    # Recombine an arithmetic noun phrase with an imperative, and move the
    # requested result before the subtotal definition. All clauses use the
    # exact same register name. Do not fit either held sentence.
    rows=R.synthetic();data=[]
    for j in range(0,len(rows),6):
        t,p,i,_=rows[j]
        original=[' '.join(x[0])for x in rows[j:j+6]]
        noun=original[0].split('subtotal be ')[1].split(' . compute ')[0]
        infix=original[1].split('subtotal take ')[1].split(' . what is ')[0]
        target=original[0].split(' . compute ')[1]
        imperative=original[2].split(' . then ')[1]
        text=[f'for the subtotal take {noun} . then {imperative}',
              f'compute {target[:-2]} if the subtotal is {infix} .']
        for s,w in enumerate(text):
            assert w not in original and w.endswith(' .')
            data.append((tuple(w.split()),p,i,s))
    assert len(set(x[0]for x in data))==288
    return data

def projections(net,x,arm,words):
    net.eval()
    with torch.inference_mode():
        h,z=net(x)
        log=z.log_softmax(2)
        raw=torch.einsum('btj,ctj->bc',log,F.one_hot(words,7).to(log.dtype))/18
        if arm=='action':
            # Select the strongest complete spelling, not independently
            # chosen roles. All aliases map to an exact signed function.
            r=raw.new_full((len(x),80),-torch.inf)
            r.scatter_reduce_(1,CIDS[None,:].expand(len(x),-1),raw,reduce='amax')
            raw=r
        if arm=='direct':raw=h
        scores=torch.stack([h,raw],1)
        assert torch.isfinite(scores).all()
        return scores.numpy()
def fit(x,tr,arm,seed):
    n=len(tr);y=torch.tensor(list(map(L.label,tr)))
    torch.manual_seed(seed)
    net=L.Language(x.shape[1])
    opt=torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.01)
    if arm=='action':
        words=ACTION
        targets=torch.tensor([action(r[1])for r in tr])
    else:
        words,_=L.code_for(y,arm,seed);targets=words[y]
    gen=torch.Generator().manual_seed(seed+827)
    costs=[]
    for _ in range(144):
        idx=torch.randint(n,(48,),generator=gen)
        direct,code=net(x[idx])
        a=F.cross_entropy(direct,y[idx]);b=F.cross_entropy(code.flatten(0,1),targets[idx].flatten())
        loss=a+(0. if arm=='direct' else 1.)*b
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        costs.append([float(a.detach()),float(b.detach())])
    return net,words,R.digest(costs)
def archive(net,words,path):
    z={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}
    z['codes']=words.numpy()
    with path.open('xb')as f:np.savez(f,**z)
    return sha256(path.read_bytes()).hexdigest()
def restore(path,expected,dim):
    import io
    b=path.read_bytes()
    if sha256(b).hexdigest()!=expected:raise ValueError('weights changed')
    with np.load(io.BytesIO(b),allow_pickle=False)as z:
        net=L.Language(dim)
        net.load_state_dict({k:torch.from_numpy(z[k])for k in z.files if k!='codes'},strict=True)
        words=torch.from_numpy(z['codes'])
    return net,words
def identity(scores):
    return sha256(scores.tobytes()).hexdigest()
def assessment(test,pred,seen):
    counts,flags=L.outcomes(test,pred[:,1],False,seen)
    counts['head_exact']=L.outcomes(test,pred[:,0],False,seen)[0]['exact']
    for i,key in enumerate(('body_first','query_first')):
        counts[key]=sum(flags[i::2])
    return counts
def foldpath(root,k,seed,arm):return root/f'fold{k}-{seed}-{arm}.npz'
def run(root,progress):
    dev=styledev()
    root.mkdir(exist_ok=False)
    receipts=[];totals={};hist=[]
    for k in range(4):
        tr=trainrows(k);test=[r for r in dev if block(r[1])==k]
        info=R.summarize(tr,test)
        assert len(tr)==432 and len(test)==72
        x=L.matrix(tr,test)
        seen=set(map(L.label,tr))
        for seed in SEEDS:
            table=totals.setdefault(seed,defaultdict(Counter))
            for arm in ARMS:
                net,words,digest=fit(x,tr,arm,seed)
                path=foldpath(root,k,seed,arm)
                h=archive(net,words,path)
                scores=projections(net,x[len(tr):],arm,words)
                check,codes=restore(path,h,x.shape[1])
                fresh=projections(check,x[len(tr):],arm,codes)
                assert scores.tobytes()==fresh.tobytes()
                counts=assessment(test,scores,seen)
                table[arm].update(counts)
                records=dict(seed=seed,k=k,arm=arm,loss=digest,state=h,predicted=identity(scores),scores=counts,
                   width=x.shape[1],stats=info)
                receipts.append(records)
                hist.append([k,seed,arm,digest,h]);progress(hist)
    gates={}
    for arm in ('rank','action'):
        gates[arm]=all(v[arm]['exact']>=100 and all(
            v[arm]['exact']>=v[q]['exact']+5 and v[arm]['complete']>v[q]['complete']
            for q in ARMS if q!=arm) for v in totals.values())
    return dict(route='prospective_semantic_vs_action',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        seeds=SEEDS,arms=ARMS,train_pin=R.digest([trainrows(k)for k in range(4)]),
        dev_pin=R.digest(dev),config=[platform.python_version(),torch.__version__,np.__version__,'deterministic CPU1 high-precision FP32'],
        totals=totals,records=receipts,gate=gates,
        contract='New syntax split by first minus collapsed second operator mod 4, test two prompt forms per expression, 288 views. Rank or action decoder requires >=100 exact, >=5 over every other decoder, and more complete paired cases on each seed. Head-only diagnostics secondary. Formal TRAIN only.')

