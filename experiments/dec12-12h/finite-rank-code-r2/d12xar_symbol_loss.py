"""Add partial semantic supervision to an exact-domain chart without
adding a prediction head or introducing new texts. This is a test of a
training loss, not the same model as the formal syntax ablation.
"""
from collections import Counter,defaultdict
from pathlib import Path
from hashlib import sha256
import d12xar_chart_check_v2 as V
import d12xar_action_control as A
W=V.modules();C=W.C;B=C.B;U=C.U;P=C.P;F=C.F;torch=C.torch;np=C.np
ARMS=('detach','alternate','rank','frequency','action')
def prepare(records,indices,arm,seed):
    # Exactly three visible slots: all 144 ordered paths. Row and
    # symbol order are bound explicitly to the chart's own enumeration.
    programs=B.lattice(3)
    cls=torch.tensor([A.L.LOOKUP[B.ext.key(p)]for p in programs])
    ids=torch.tensor([programs.index(records[j][1])for j in indices])
    query=cls[ids]
    if arm=='action':
        code=torch.tensor([A.action(p)for p in programs])
    else:
        table,_=A.L.code_for(query,arm,seed)
        code=table[cls]
        assert all(torch.equal(code[k],code[block[0]])for block in B.eqs(3).values()for k in block)
    # One-hot incidence times a normalized distribution over paths gives
    # the probability of each supervised local event, not independent
    # free predictions. All paths remain in scope (even presently illegal).
    incidence=F.one_hot(code,7).float().flatten(1)
    target=7*torch.arange(18)[None,:]+code[ids]
    assert incidence.shape==(144,126)and incidence.sum(1).eq(18).all()
    assert incidence[ids].gather(1,target).eq(1).all()
    return incidence,target

def marginal(z,data):
    mat,tgt=data
    return -(z.softmax(1)@mat).gather(1,tgt).clamp_min(1e-30).log().mean()
def contract(data):
    m,ids=data
    z=torch.linspace(-2.,2.,steps=144*3,dtype=torch.float64).reshape(3,144).requires_grad_()
    compact=marginal(z,(m.double(),ids[:3]))
    slow=torch.stack([z[j].logsumexp(0)-z[j][m[:,col].bool()].logsumexp(0)
                     for j,line in enumerate(ids[:3])for col in line]).mean()
    assert torch.allclose(compact,slow,rtol=1e-12,atol=1e-12)
    g1=torch.autograd.grad(compact,z)[0];g2=torch.autograd.grad(slow,z)[0]
    assert torch.allclose(g1,g2,rtol=1e-12,atol=1e-12)
def learn(seed,arm,main,aux,rows):
    if arm in ('detach','alternate'):return W.fit(seed,main,aux,arm)
    raw=[q for q,_ in main]
    slot=[q for q in raw if q[1][1].shape[1]==3]
    assert len(slot)==1
    data=prepare(rows,slot[0][0],arm,seed)
    contract(data)
    net=C.init(raw,'detach',seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=.02)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=C.STEPS,eta_min=.0005)
    costs=[]
    for step in range(C.STEPS):
        net.train();opt.zero_grad(set_to_none=True)
        primary=relation=0.;n=m=0;extra=None
        for (ids,x,y,maps,q,gold),active in main:
            z,g=net(*x);logit=C.chart(net,z,g,maps,q)
            primary+=(logit.logsumexp(-1)-logit.masked_fill(~gold,-torch.inf).logsumexp(-1)).sum()
            relation+=W.choose(z,active,'alternate');n+=len(ids)
            if x[1].shape[1]==3:extra=marginal(logit,data)
        assert extra is not None
        for ids,x,y in aux:
            z,g=net(*x)
            relation+=W.terms(z,y);m+=len(ids)
        loss=primary/n+.50*relation/(n+m)+extra
        loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step();sched.step();costs.append(float(loss.detach()))
    return net.eval(),costs

def run(src,progress,cache):
    T,AUX,L=U.read(src);f,g,meta=U.groups(T,AUX)
    hist=[];folds=[];total=defaultdict(Counter)
    for k in range(3):
        tr=[r for r,j in zip(T,f)if j!=k]
        aux=[r for r,j in zip(AUX,g)if j!=k]
        rows=[r for r in tr if r[4]is None]
        test=[r for r,j in zip(T,f)if j==k and r[4]is None]
        assert not {r[0]for r in tr+aux}&{r[0]for r in test}
        main,_=W.prepare(rows,L);support=C.pack(aux,L)
        view=[(r[0],r[2])for r in test]
        held=C.primary([(t,None,ns,None,None)for t,ns in view],None,supervised=False)
        geom,pair,_=P.train_models(tr,aux,L,arms=('typed',))
        base=[U.standard(z)+U.standard(P.pair_score(pair,t))for z,(t,ns)in zip(P.predict(geom['typed'],view,'typed'),view)]
        def evaluate(all_z):
            exact=[]
            for (t,p,x,y,h),z,b in zip(test,all_z,base,strict=True):
                pred,num=U.decode(x,(b+U.standard(z))[None,:])
                right=B.ext.key(pred)==B.ext.key(p)
                assert not right or num==y
                exact.append([int(right),int(num==y),len(x)])
            return exact
        block={};trials={};comparisons={}
        for arm in ARMS:
            z=[]
            for seed in C.SEEDS:
                net,path=learn(seed,arm,main,support,rows)
                lines=C.scores(net,held);z.append(lines)
                hist.append([k,arm,seed,B.fingerprint(path)])
                progress(hist)
            means=[np.mean(v,0)for v in zip(*z,strict=True)]
            block[arm]=evaluate(means)
            trials[arm]=[sum(v[0]for v in evaluate(lines))for lines in z]
            comparisons[arm]=Counter()
            for row,ref in zip(block[arm],block['alternate'if 'alternate'in block else 'detach']):
                comparisons[arm].update(n=1,exact=row[0],numeric=row[1],three_exact=row[0]*(row[2]==3),three_n=(row[2]==3))
                if arm!='detach':comparisons[arm].update(win=row[0]>ref[0],loss=row[0]<ref[0])
            total[arm].update(comparisons[arm])
        digest=cache(k,np.array([block[q]for q in ARMS],dtype=np.int16))
        folds.append(dict(scores=comparisons,per_seed=trials,decisions=digest))
        P.matrix.cache_clear()
    gates={}
    for a in ('rank','action'):
        gates[a]=all(total[a]['exact']>=total[b]['exact']+5 and
            sum(q['scores'][a]['exact']>q['scores'][b]['exact']for q in folds)>=2
            for b in ARMS if b!=a)
    return dict(route='chart_symbol_marginal',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
         controls=ARMS,seeds=C.SEEDS,folds=folds,history=hist,totals=total,admission=gates,meta=meta,
         scope='TRAIN 409 reused grouped. Auxiliary 18 code symbols applied to 390 three-visible examples only, not at inference. Direct supervised action labels are specific source spelling; rank labels alias invariant. Win/loss vs alternate. No held data. +5 full functions, >=2 positive folds vs every other arm required.')

