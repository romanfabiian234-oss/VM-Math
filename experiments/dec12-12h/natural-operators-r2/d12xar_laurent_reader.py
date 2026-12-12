"""Signed monomial interactions as a learned cross-slot scoring factor.

Cue groups are authored hypotheses, not semantic labels or hard priors.
Only numeral-masked tokens cross the feature boundary.
"""
import math,random
from itertools import combinations
from functools import lru_cache
from collections import Counter,defaultdict
import d12xar_laurent as L
N=L.N;B=N.B;H=N.H;U=N.U;K=N.K;np=N.np;torch=N.torch
F=torch.nn.functional;nn=torch.nn
GROUPS=tuple(set(s.split())for s in (
 'start started begins beginning initially had has have now currently before',
 'use used ate gives gave gives sold spent lost removes removed fewer',
 'received gets collected bought arrived adds increases additional more extra',
 'want wants needed need needs goal must still enough require required afford',
 'remaining remain remainder left change back returned returns refund rest unused',
 'total together combined altogether all sum entire both complete overall full',
 'more fewer less than compared difference shorter longer older younger apart',
 'each per every apiece equally equal equally evenly same share shared split divide divided average',
 'times factor twice double half triple ratio as',
 'cost costs price prices value worth paid pays paying pay spend budget $ dollars cents',
 'profit earns earned earn receives wages income revenue sold selling sale sells sales makes made',
 'discount discounted off cheaper saved saves save saving',
 'seconds minutes hours days weeks months years second minute hour day week month year',
 'daily weekly annually hourly monthly yearly normally usually regular normally',
 'packs package packages bundles pair pairs boxes box bag bags rows groups group cartons dozen shelf shelves',
 'fills fit holds contains contain holding carrying carry handle can seat seats seats capacity',
 'with from by of for in out at into between among to',
 'how what who where when which whose find',
 'if will would could should after before until then',
 'but however only except without instead while whereas other than not',
 'speed faster slower rate distance long far traveled drove walked miles feet meters height length width area',
 'remaining need many much total does cost difference question',
 'produced produces produce makes make creates sells uses consumes reads saves gets earns spends works',
))
STOP=set('of the their her his its our my them him it a an is was were by and that each how what who for in this to from has have all per many much if after over as one then another'.split())
END=set('.!?;')
def bits(words):
    s=set(words)
    return [float(bool(g&s))for g in GROUPS]
def tags(words):
    return {U.canon(w)for w in words if w not in STOP and w.isalpha()}
def event(t):
    pos=[j for j,w in enumerate(t)if w=='<n>'];n=len(pos)
    assert 3<=n<=6
    marks=[i for i,w in enumerate(t)if w in END]
    ask=[j for j,w in enumerate(t)if w in ('how','what','when','who','which')]
    q=ask[-1]if ask else max([j+1 for j in marks if j<len(t)-1]+[0])
    goal=t[q:];g=tags(goal);gm=bits(goal)
    left=[];right=[];anchors=[];roles=[]
    for j in pos:
        lo=max([-1]+[s for s in marks+pos if s<j]);hi=min([len(t)]+[s for s in marks+pos if s>j])
        a,b=t[max(j-7,lo+1):j],t[j+1:min(j+8,hi)]
        u,v=tags(a),tags(b);left.append(u);right.append(v)
        root=next((U.canon(w)for w in b if w.isalpha()and w not in STOP),None)
        anchors.append(root)
        l,r=bits(a),bits(b)
        roles.append(l+r+[x*y for x,y in zip(l,gm)]+[x*y for x,y in zip(r,gm)]
                     +[j>=q,bool(u&g),bool(v&g),root in g,'$'in a[-1:],
                        any(w in a+b for w in ('per','each','every')),
                        bool(b and b[0]in ('times','more','fewer','less'))])
    arcs=[]
    for i,a in enumerate(pos):
        for j,b in enumerate(pos):
            l,r=sorted((a,b));center=t[l+1:r]
            z=[anchors[i]is not None and anchors[i]==anchors[j],anchors[i]in left[j],anchors[i]in right[j],
               anchors[i]in g,anchors[j]in g,bool(left[i]&left[j]),bool(right[i]&right[j]),bool(left[i]&right[j]),
               bool(right[i]&left[j]),bool(right[i]&g&right[j]),not set(center)&END,
               '<n>'not in center,a<b,abs(i-j)==1]
            arcs.append(z+bits(center))
    return gm+bits(t),roles,arcs
@lru_cache(maxsize=600)
def features(t,arm):
    base=U.cue(t,'bound');ev=event(t);n=t.count('<n>')
    d,u,v=[np.asarray(a,np.float32)for a in base]
    x,y,z=[np.asarray(a,np.float32)for a in ev]
    if arm=='masked':x*=0;y*=0;z*=0
    if arm=='misbind':
        perm=list(range(n));rng=random.Random(int(B.fingerprint(t),16))
        while any(i==v for i,v in enumerate(perm)):rng.shuffle(perm)
        y=y[perm];z=z.reshape(n,n,-1)[perm][:,perm].reshape(n*n,-1)
    return np.r_[d,x],np.c_[u,y],np.c_[v,z].reshape(n,n,-1)
def keys(n,p,kind):
    i,j,k,u,v=p
    pairs=list(combinations(range(n),2))
    if kind=='tree':
        # Source geometry, but all aliases trained by their joint likelihood.
        roles={i:u,j:u if u in (0,2)else u+4,k:8+v}
        oriented=(0,4,2,5,1,3)
        d={(min(i,j),max(i,j)):u if i<j else oriented[u]}
        for b in (i,j):d[min(b,k),max(b,k)]=6+(v if b<k else oriented[v])
        glob=int(v in (3,5))
    else:
        state=L.signature(n,p);roles=dict(enumerate(state['role']))
        d={pair:s+1 for pair,s in zip(pairs,state['edge'])}
        if kind=='duplicate':
            for a,b in combinations(sorted((i,j,k)),2):
                d[a,b]=roles[i+j+k-a-b]
        glob=state['inv']
    out=[16*a+roles[a]for a in sorted((i,j,k))]
    out+=[16*(n+pairs.index(pair))+d[pair]for pair in combinations(sorted((i,j,k)),2)]
    out.append(16*(n+len(pairs))+glob)
    return tuple(out)
def kind(arm):return arm if arm in ('tree','duplicate')else 'law'
@lru_cache(None)
def chart(n,layout):
    plans=B.lattice(n);width=16*(n+n*(n-1)//2)+2
    table=torch.zeros((len(plans),width))
    ix=torch.tensor([keys(n,p,layout)for p in plans])
    table.scatter_(1,ix,1.)
    assert torch.all(table.sum(1)==7)
    count=torch.empty(len(plans))
    for j in B.eqs(n).values():
        count[j]=len(j)
        if layout!='tree':assert torch.equal(table[j],table[j[0]].expand(len(j),-1))
    return table.T.contiguous(),count.log()
class Reader(nn.Module):
    def __init__(self,features):
        super().__init__()
        a,b,c=[z.shape[-1]for z in features];m=40
        self.doc=nn.Linear(a,m);self.node=nn.Linear(b,m);self.arc=nn.Linear(c,m)
        self.update=nn.Sequential(nn.Linear(4*m,m),nn.LayerNorm(m),nn.GELU())
        self.gate=nn.Sequential(nn.Linear(4*m,m),nn.LayerNorm(m),nn.GELU())
        self.role=nn.Linear(m,16);self.link=nn.Linear(m,16);self.flag=nn.Linear(2*m,2)
        self.drop=nn.Dropout(.17)
    def forward(self,d,u,v):
        n=u.shape[1]
        doc=F.gelu(self.doc(self.drop(d)))
        nodes=F.gelu(self.node(self.drop(u)))
        links=F.gelu(self.arc(self.drop(v)))
        i,j=torch.triu_indices(n,n,offset=1)
        mask=(1.-torch.eye(n))[None,:,:,None]
        at=(links*mask).sum(2)/(n-1)
        other=(nodes.sum(1,keepdim=True)-nodes)/(n-1)
        h=self.update(torch.cat((nodes,other,at,doc[:,None].expand_as(nodes)),-1))
        edges=self.gate(torch.cat((h[:,i],h[:,j],links[:,i,j],links[:,j,i]),-1))
        return torch.cat((self.role(self.drop(h)).flatten(1),self.link(self.drop(edges)).flatten(1),
            self.flag(self.drop(torch.cat([doc,h.mean(1)],-1)))),-1)
def pack(masked,arm):
    groups=defaultdict(list)
    for i,t in enumerate(masked):groups[t.count('<n>')].append(i)
    out=[]
    for n,index in sorted(groups.items()):
        rows=[features(masked[i],arm if arm in ('masked','misbind')else 'law')for i in index]
        obs=tuple(torch.from_numpy(np.stack(v))for v in zip(*rows))
        out.append((n,index,obs,chart(n,kind(arm))))
    return out
def targets(packed,plans,arm,seed):
    rng=random.Random(seed+4567);out=[]
    for n,index,obs,(C,mass)in packed:
        bank=[plans[j]for j in index]
        if arm=='permuted':
            temp=list(range(len(bank)))
            if len(temp)>1:
                while any(i==j for i,j in enumerate(temp)):rng.shuffle(temp)
            bank=[bank[j]for j in temp];assert Counter(bank)==Counter(plans[j]for j in index)
        keep=torch.zeros(len(index),len(mass),dtype=torch.bool)
        for a,p in enumerate(bank):keep[a,B.eqs(n)[B.ext.key(p)]]=True
        assert keep.any(1).all()
        out.append((obs,C,mass,keep))
    return out
def train(batch,seed,steps):
    torch.manual_seed(seed);net=Reader(batch[0][0])
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.02)
    decay=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=steps,eta_min=.00035)
    history=[]
    for step in range(steps):
        opt.zero_grad(set_to_none=True);loss=0.;total=0
        for obs,C,mass,mask in batch:
            raw=net(*obs)@C-mass
            term=raw.logsumexp(1)-raw.masked_fill(~mask,-torch.inf).logsumexp(1)
            loss+=term.sum();total+=len(term)
        loss/=total
        loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
        opt.step();decay.step();history.append(float(loss.detach()))
    return net.eval(),history
@torch.no_grad()
def predict(model,held):
    rows=[None]*sum(len(index)for n,index,x,c in held)
    for n,index,obs,(C,mass)in held:
        scores=(model(*obs)@C).double().numpy()
        for i,z in zip(index,scores,strict=True):rows[i]=z
    assert all(np.isfinite(z).all()for z in rows)
    return np.concatenate(rows)
