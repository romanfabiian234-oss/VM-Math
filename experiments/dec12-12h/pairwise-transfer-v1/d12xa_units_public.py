"""VM-Math quantity-frame extension. Opt-in scientific reproduction only.
Needs d12xa_pairwise_public and its dependencies. Trains solely from pinned
GSM8K TRAIN, optionally evaluates GSM8K TEST in the strict integer frontend.
All four reference variants and the candidate use signed path decoding.
Two-slot prompts always use legacy geometry. No author question boundary,
slot magnitudes, dataset labels or model weights enter the text features.
Arithmetic exactness does not certify the intended language interpretation.
No default change; predetermined broader admission criterion failed on SVAMP.
"""
from typing import NamedTuple
from collections import defaultdict
import random
from d12xa_pairwise_public import (Path,lru_cache,combinations,Counter,sha256,
        argparse,json,np,torch,F,B,G,decode,normalize,groups,TEST,read,indices,standard)
ARMS=('legacy','bound','mean','slots','shuffle')

TIME=set('year month week day hour minute second night morning afternoon evening weekend weekday'.split())
MONEY=set('money dollar cent price cost pay value sell bought earn purchase buy save spend spent charge profit budget'.split())
FREQUENCY=dict(daily='day',hourly='hour',weekly='week',monthly='month',yearly='year',annually='year')
CUE=set('per each every apiece individually'.split())
SKIP=set('more less fewer extra additional times such also and each per every than very about some there now then already just of each in to for with during by this that his them other another first second next the a an every how what which many much is do can could far long if as does after he she on so its different still total left remaining'.split())
ACTION=set('gave give sells sold bought buys has have had spent paid pay lost ate used make made received earn get got added purchase took costs need spend cost work walk run driven traveled made drove takes take pay'.split())
PUNCT=set('!?.,;:')
def canon(s):
    if s in ('people','men','women','children','mice','feet'):return dict(people='person',men='man',women='woman',children='child',mice='mouse',feet='foot')[s]
    if s in ('glasses','boxes','bunches','inches','classes','buses','dishes','matches'):return s[:-2]
    return G.lemma(s)
def words(tokens):
    return tuple(canon(w)for w in tokens if w.isalpha() and w not in SKIP and w not in ACTION and w not in FREQUENCY)
def unit(tokens):
    if tokens and tokens[0]=='$':return 'money'
    w=words(tokens)
    return ('money' if w[0]in ('dollar','cent') else w[0])if w else None
class Frame(NamedTuple):
    num:str|None
    denom:str|None
    aliases:frozenset
    rate:bool
    amount:bool
    money:bool
    time:bool
    ratio:bool
    price:bool
    comparative:bool
    for_amount:bool
def slot(left,right):
    l,r=left[-6:],right[:7]
    rs=tuple(w for w in r if w not in ('-',"'"))
    price=bool(l and l[-1]=='$')
    ratio=bool(rs and rs[0]in ('times','fold'))
    comparative=bool(rs and rs[0]in ('more','less','fewer','extra','additional'))
    per=next((i for i,w in enumerate(rs)if w in CUE),len(rs))
    n='money' if price else 'ratio'if ratio else unit(rs[:min(3,per)])
    explicit=per<len(rs)
    d=unit(rs[per+1:per+4])if explicit else None
    if d is None and 'for'in rs:
        d=unit(rs[rs.index('for')+1:rs.index('for')+4])
    before=next((i for i in reversed(range(len(l)))if l[i]in CUE),None)
    if before is not None and d is None:d=unit(l[before+1:before+4])
    if not d:
        d=next((FREQUENCY[w]for w in rs if w in FREQUENCY),None)
    if not d:
        d=next((canon(rs[i+1])for i in range(len(rs)-1)if rs[i]in ('a','an')and canon(rs[i+1])in TIME),None)
    alias=frozenset(words(rs[:min(3,per)]))
    f=bool(l and l[-1]=='for')
    rate=bool(d or explicit or before is not None or ratio)
    return Frame(n,d,alias,rate,not rate,n=='money',n in TIME,ratio,price,comparative,f)
@lru_cache(maxsize=2400)
def extract(t):
    ix=[i for i,w in enumerate(t)if w=='<n>']
    spans=[i for i,w in enumerate(t)if w in PUNCT or w=='<n>']
    out=[]
    for i in ix:
        l=max((k for k in spans if k<i),default=-1)
        r=min((k for k in spans if k>i),default=len(t))
        out.append(slot(t[l+1:i],t[i+1:r]))
    asks=[i for i,w in enumerate(t)if w in ('how','what','which')]
    start=asks[-1]if asks else max((i+1 for i,w in enumerate(t[:-1])if w in '.!?'),default=0)
    ask=t[start:]
    goal=set(words(ask[:6]))
    if set(map(canon,ask))&MONEY or '$'in ask:goal.add('money')
    return tuple(out),frozenset(goal),bool(set(ask)&CUE)
def relation(a,b):
    same=a.num is not None and a.num==b.num
    diff=bool(a.num and b.num and not same)
    denom=bool(a.denom and a.denom==b.num)
    rev=bool(a.num and a.num==b.denom)
    return [same,diff,denom,rev,a.rate and not b.rate,
        bool(a.denom and a.denom==b.denom),a.money and not b.money,
        a.time and not b.time,a.num in b.aliases,a.denom in b.aliases,
        bool(a.aliases&b.aliases),a.rate and b.time,b.rate and a.time,
        bool(diff and (a.rate or b.rate)),a.ratio or b.ratio,
        a.for_amount and b.money,b.for_amount and a.money,
        a.comparative and not b.comparative]
def test_features():
    def q(s):return extract(tuple(s.split()))[0]
    a,b=q('she needs <n> boxes . each box has <n> socks .')
    assert a.num=='box' and b.denom=='box' and b.num=='sock' and relation(a,b)[3]
    a,b=q('joe gets $ <n> per hour and works <n> hours .')
    assert a.money and a.denom=='hour' and b.time and relation(a,b)[2]
    a,b=q('nya fed <n> mice and <n> mice .')
    assert relation(a,b)[0]
    a,b=q('she made <n> loaves daily for <n> days .')
    assert a.denom==b.num=='day'
    a,b=q('he has <n> more crayons than <n> friends .')
    assert a.comparative and not b.comparative
    return 5

ORIG=G.lexical
def extra(t,kind):
    slots,goal,asked=extract(t)
    n=len(slots);m=max(n,3)
    p=list(range(n))
    if kind=='shuffle':
        rng=random.Random(int(B.fingerprint(t),16))
        while n>1 and any(i==j for i,j in enumerate(p)):rng.shuffle(p)
    if kind not in ('bound','shuffle','mean','slots'):raise ValueError(kind)
    units=[slots[i]for i in p]
    xs=[[a.num in goal,a.denom in goal,bool(a.aliases&goal),a.num is not None,a.denom is not None,*a[3:]] for a in units]
    rs=[relation(a,b)for a in units for b in units]
    if kind=='slots':rs=[[0.]*len(rs[0])]*len(rs)
    zero=[0.]*len(rs[0])
    if kind=='mean':
        xs=[np.mean(xs,axis=0).tolist()]*n
        rs=[np.mean([rs[i*n+j]for i in range(n)for j in range(n)if i!=j],axis=0).tolist()]*(n*n)
    doc=[asked,any(a.rate for a in slots),any(a.ratio for a in slots),'money'in goal, bool(goal&TIME)]
    return doc,xs+[[0.]*len(xs[0])]*(m-n),[rs[i*n+j]if max(i,j)<n else zero for i in range(m)for j in range(m)]
def augmented(t,kind):
    a,b,c=ORIG(t,'bound')
    x,y,z=extra(t,kind)
    return a+x,[p+q for p,q in zip(b,y,strict=True)],[p+q for p,q in zip(c,z,strict=True)]


def cue(t,mode):
    if mode=='legacy':return ORIG(t,'bound')
    return augmented(t,mode)

def inputs(rows,mode,fit):
    groups=defaultdict(list)
    for j,r in enumerate(rows):groups[max(3,len(r[1]))].append(j)
    packs=[]
    for n,idx in groups.items():
        doc,slots,pairs=zip(*(cue(rows[j][0],mode) for j in idx))
        data=tuple(torch.tensor(x,dtype=torch.float64) for x in (doc,slots,pairs))
        y=None
        if fit:
            y=torch.zeros((len(idx),len(B.lattice(n))),dtype=torch.bool)
            for j,i in enumerate(idx):
                ids=B.eqs(n)[B.ext.key(rows[i][2])];y[j,ids]=True
            if not y.any(1).all():raise ArithmeticError('label absent')
        packs.append((n,idx,data,y))
    return packs
def fit(T,mode):
    pack=inputs([(t,ns,p)for t,p,ns,y,h in T],mode,True)
    data=pack[0][2]
    w=[torch.zeros(x.shape[-1],k,dtype=torch.float64,requires_grad=True) for x,k in zip(data,(24,14,10))]
    opt=torch.optim.LBFGS(w,max_iter=65,line_search_fn='strong_wolfe')
    def close():
        opt.zero_grad(set_to_none=True);loss=2*sum(x.square().sum() for x in w)
        for n,ids,d,y in pack:
            z=G.forward(d,w,n)
            loss=loss+(z.logsumexp(-1)-z.masked_fill(~y,-torch.inf).logsumexp(-1)).sum()
        loss.backward();return loss
    opt.step(close)
    if not all(torch.isfinite(x).all() for x in w):raise ArithmeticError('nonfinite fit')
    return tuple(x.detach() for x in w)
def predict(w,view,mode):
    out=[None]*len(view)
    for n,idx,data,_ in inputs(view,mode,False):
        logits=G.forward(data,w,n).numpy()
        for j,i in enumerate(idx):out[i]=logits[j]
    return out

@lru_cache(maxsize=2048)
def pair_inputs(t,mode):
    doc,slot,pair=cue(t,mode)
    n=t.count('<n>');m=len(slot)
    return np.array([doc+slot[i]+slot[j]+pair[i*m+j]+pair[j*m+i] for i,j in combinations(range(n),2)],dtype=np.float64)

def fit_pairs(rows,labels,mode):
    xx=[];yy=[];weight=[]
    for t,*_ in rows:
        truth=labels[t];x=pair_inputs(t,mode)
        for k,pair in enumerate(combinations(range(t.count('<n>')),2)):
            if pair not in truth:continue
            xx.append(x[k]);yy.append(truth[pair]);weight.append(3/len(truth))
    x=torch.tensor(np.array(xx));y=torch.tensor(yy);mass=torch.tensor(weight,dtype=x.dtype)
    w=torch.zeros(x.shape[1],8,dtype=x.dtype,requires_grad=True)
    opt=torch.optim.LBFGS([w],max_iter=85,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad(set_to_none=True)
        loss=mass@sum(F.cross_entropy(a,b,reduction='none')for a,b in zip((x@w).split((6,2),1),y.T))+3*w.square().sum()
        loss.backward();return loss
    opt.step(objective)
    if not torch.isfinite(w).all():raise ArithmeticError('nonfinite weights')
    return w.detach().numpy()



def train_arms(primary,aux,labels,arms=ARMS):
    if 'legacy' not in arms or not set(arms)<=set(ARMS):raise ValueError('mode contract')
    physical=[r for r in primary if r[4]is None]
    return {a:(fit(primary,a),fit_pairs(physical+aux,labels,a))for a in arms}

def predict_arms(models,view):
    if not view:return
    geom={a:predict(w,view,a)for a,(w,r)in models.items()}
    for h,(t,ns) in enumerate(view):
        vals=ns if len(ns)>2 else ns+(B.lexical(t),)
        out={}
        for arm,(_,w) in models.items():
            joint=geom['legacy'][h]
            if len(ns)>2:
                z=pair_inputs(t,arm)@w
                op=z[:,:6]-np.logaddexp.reduce(z[:,:6],axis=1)[:,None]
                direct=z[:,6:]-np.logaddexp.reduce(z[:,6:],axis=1)[:,None]
                pair,label,flag=indices(len(ns))
                score=(op[pair,label]+direct[pair,flag]).sum(1)
                joint=standard(geom[arm][h])+standard(score)
            out[arm]=decode(vals,joint[None,:])
        yield out

def predict_text(models,text):
    """Strict signed-integer frontend; unsupported literals return None."""
    try:_,view=normalize(text)
    except ValueError:return None
    return next(predict_arms(models,[view]))['bound']

def replay(train,test=None):
    if not __debug__:raise RuntimeError('requires active source and consistency checks')
    test_features()
    T,A,L=read(train)
    folds,aux,_=groups(T,A)
    counts=Counter();deltas=[]
    for j in range(3):
        chosen=[r for r,k in zip(T,folds) if k!=j]
        extra=[r for r,k in zip(A,aux) if k!=j]
        held=[r for r,k in zip(T,folds) if k==j and r[4]is None]
        estimates=predict_arms(train_arms(chosen,extra,L),[(r[0],r[2])for r in held])
        parts=Counter()
        for output,(_,gold,_,answer,_) in zip(estimates,held,strict=True):
            for k,(p,y) in output.items():
                exact=B.ext.key(p)==B.ext.key(gold)
                if exact and y!=answer:raise ArithmeticError('incorrect replay')
                parts[k]+=int(exact)
        deltas.append(parts['bound']-parts['legacy']);counts.update(parts)
    result=dict(train_only_blocked=dict(physical=409,extra=len(A),exact=counts,deltas=deltas))
    if test is not None:
        buf=Path(test).read_bytes()
        if sha256(buf).hexdigest()!=TEST:raise ValueError('expected pinned GSM8K TEST')
        rows=[json.loads(line) for line in buf.splitlines()]
        inputs=[];ids=[]
        for j,row in enumerate(rows):
            try:clean,pair=normalize(row['question'])
            except ValueError:continue
            inputs.append(pair);ids.append(j)
        estimates=list(predict_arms(train_arms(T,A,L),inputs))
        correct=Counter()
        for j,pred in zip(ids,estimates,strict=True):
            answer=B.final(rows[j]['answer'])
            for k,(p,y) in pred.items():correct[k]+=int(y==answer)
        result['gsm8k_strict']=dict(total=len(rows),attempted=len(ids),correct=correct)
    return result
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--train',type=Path,required=True);parser.add_argument('--test',type=Path)
    args=parser.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    print(json.dumps(replay(args.train,args.test),indent=2))
