"""Repair phrase-order sensitivity on the explicit subtotal micro-language.
No assumptions about arbitrary temporal word problems. Narrow deterministic
control is included; its output is a baseline, not an improvement in weights.
"""
from pathlib import Path
from collections import Counter,defaultdict
from hashlib import sha256
import d12xar_clause_audit as Q
C=Q.C;L=C.L;R=C.R;E=C.E;torch=C.torch;F=C.F;np=C.np
def split(t):
    idx=[i+1 for i,w in enumerate(t) if w in ('.','?','!')]
    if len(idx)==2 and idx[-1]==len(t):
        return t[:idx[0]],t[idx[0]:]
def explicit(t):
    # Return a sorted view ONLY for the two authored ordinal micro-productions.
    # This is a formal protocol, not a general natural-language validator.
    z=split(t)
    if not z:return t
    a,b=z
    if a.count('subtotal')!=1 or b.count('subtotal')!=1:return t
    if any(w in t for w in ('then','after','before','later','previously','now','changed')):return t
    if not (a[:2]==('what','is')or a[:1]==('compute',)):return t
    if not (b[:4]==('let','the','subtotal','be')or b[:4]==('for','the','subtotal','take')):return t
    return b+a

def reverse(t):
    left,right=split(t)
    return right+left
def features(t):
    # Globally order-invariant, internally ordered. No marker for which
    # clause is a statement/goal or for the positions of named operands.
    out=Counter()
    for clause in split(t):
        for k,v in L.features(clause).items():out[k]+=v
    return out
def symmetric(tr,te):
    x=[features(r[0]) for r in tr+te];freq=Counter(k for r in x[:len(tr)]for k in r)
    vocab={k:j for j,k in enumerate(sorted(k for k,v in freq.items()if 2<=v<len(tr)))}
    vals=np.zeros((len(x),len(vocab)),np.float32)
    for i,r in enumerate(x):
        for k,n in r.items():
            if k in vocab:vals[i,vocab[k]]=n**.5
    return F.normalize(torch.from_numpy(vals),dim=1)*8
def train(x,tr,seed,flip):
    n=len(tr);y=torch.tensor(list(map(L.label,tr)))
    torch.manual_seed(seed)
    model=L.Language(x.shape[1])
    opt=torch.optim.AdamW(model.parameters(),lr=.007,weight_decay=.01)
    targets=torch.tensor([C.action(r[1])for r in tr])
    gen=torch.Generator().manual_seed(seed+827)
    coins=torch.Generator().manual_seed(seed+902)
    costs=[]
    for step in range(144):
        idx=torch.randint(n,(48,),generator=gen)
        shift=torch.randint(2,(48,),generator=coins)*n*int(flip)
        direct,code=model(x[idx+shift])
        a=F.cross_entropy(direct,y[idx]);b=F.cross_entropy(code.flatten(0,1),targets[idx].flatten())
        loss=a+b
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        costs.append([float(a.detach()),float(b.detach())])
    return model,R.digest(costs)
def evaluate(rows,z):
    result=Counter()
    for (t1,t2,p,i,k),a,b in zip(rows,z[::2],z[1::2],strict=True):
        h=L.LOOKUP[E.key(p)];correct=a==h;rev=b==h
        result.update(n=1,first=int(correct),second=int(rev),both=int(correct and rev),
            changed=int(a!=b),loss=int(correct and not rev),gain=int(rev and not correct))
    return result
def controls():
    # Here x is the current register; swapping the two updates changes
    # the actual expression. Bag-of-clauses cannot represent the contrast.
    found=Counter()
    for add in ('first','second','third'):
        for mul in ('first','second','third'):
            if add==mul:continue
            a=tuple(f'add the {add} input to the subtotal .'.split())
            b=tuple(f'multiply the subtotal by the {mul} input .'.split())
            assert features(a+b)==features(b+a)
            assert explicit(a+b)==a+b and explicit(b+a)==b+a
            values={'first':2,'second':3,'third':5}
            i,j=values[add],values[mul]
            assert (10+i)*j!=10*j+i
            found.update(different=1,symmetric_collisions=1,guard_unchanged=1)
    return found
def run(progress):
    L.setup()
    pool=Q.clauses();acc={};history=[]
    for seed in C.SEEDS:acc[seed]=defaultdict(Counter)
    for k in range(4):
        tr=C.trainrows(k);held=[r for r in pool if C.block(r[2])==k]
        n=len(tr)
        # Augment only training rows whose style is known to describe
        # an order-independent definition. Exactly the same number of
        # sampled rows. Never reverse a sequential 'then' instruction.
        ext=[(reverse(t) if s in (0,1) else t,p,i,s)for t,p,i,s in tr]
        test=[(t,)for row in held for t in row[:2]]
        fixed=[(explicit(t[0]),)for t in test]
        assert all(a==b for a,b in zip(fixed[::2],fixed[1::2]))
        assert all(split(r[0])for r in tr+test)
        assert not {r[0]for r in tr+ext}&{r[0]for r in test}
        ordinary=L.matrix(tr,ext+test+fixed)
        invariant=symmetric(tr,ext+test)
        assert torch.equal(invariant[2*n::2],invariant[2*n+1::2])
        for seed in C.SEEDS:
            for mode,x in [('plain',ordinary),('augmented',ordinary),('unordered',invariant)]:
                net,h=train(x,tr,seed,mode=='augmented')
                logits=C.projections(net,x[2*n:], 'action',C.ACTION)[:,1]
                choice=logits.argmax(1)
                acc[seed][mode].update(evaluate(held,choice[:len(test)]))
                if mode=='plain':acc[seed]['rule'].update(evaluate(held,choice[len(test):]))
                history.append([k,seed,mode,h]);progress(history)
    for i,seed in enumerate(C.SEEDS):
        r=acc[seed];assert r['plain']['first']==[540,569,564][i] and r['plain']['second']==[110,117,119][i]
        assert r['rule']['changed']==0 and r['rule']['both']==r['plain']['first']
    return dict(route='matched_clause_control',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        counts=acc,negative_controls=controls(),history=history,
        gate={a:all(r[a]['both']>r['rule']['both'] and r[a]['first']>=r['plain']['first']for r in acc.values())for a in ('augmented','unordered')},
        bounds='Purely formal development. Counts 576 pairs per seed. Rule is conditional on an explicit production contract. Unordered encoder cannot handle temporal update chains. Require more fully correct pairs than rule without first-order regression on every seed, or no learned adoption.')

