"""Local generation, refit and exhaustive checks. No data or weights fetched.

Use the strict language only. Recognition and actor alignment are supplied by
the closed grammar. Learned directions see four anonymous clauses, no values
or recognized operation labels. The explicit grammar is also a complete solver.
"""
from itertools import permutations,product
from collections import Counter
from hashlib import sha256
import argparse,json,platform
import numpy as np
import torch
import d12xar_inventory_v2 as I
import d12xar_incidence as P

SEEDS=(713,997,1201)
def syntax(o,c,a,b,p,q,order):
    """Representative for an anonymous orbit; order[-1] is the requested field."""
    values=(41,11,5,41+11*p+5*q)
    directions=(1,p,q,-1)
    def make(role,ask):
        sign=directions[role]
        index=(2*o,6+int(p==-1)if not a else 7+a,6+int(q==-1)if not b else 7+b,2*c+1)[role]
        words=I.TEMPLATES[index][1+ask].split()
        who='vera';other='mike'
        slot=dict(U='coins',H=who,N=str(values[role]),A=other if sign>0 else who,B=who if sign>0 else other)
        form=' '.join(slot.get(w,w)for w in words)
        if role in (1,2):
            time=I.TIMES[role-1]
            form=(form+' '+time)if ask else(time+' '+form)
        return form+('?'if ask else'.')
    text=' '.join(make(role,i==3)for i,role in enumerate(order))
    f=I.parse(text)
    assert f and f.roles==order and f.directions==tuple(directions[i]for i in order)
    assert I.feasible(f)==values[order[-1]]
    return text,f
def train_view():
    # Exactly one identity per orbit. No changing nouns or actors left
    # after anonymization. The original experiment de-duplicated four.
    out={}
    for style,target,p,q in product(range(4),range(4),(1,-1),(1,-1)):
        for body in permutations(i for i in range(4)if i!=target):
            _,f=syntax(style//2,style//2,style,style,p,q,(*body,target))
            assert out.setdefault(f.tokens,f.directions)==f.directions
    assert len(out)==384
    return list(out),list(out.values())
def population():
    for o,c,a,b,p,q in product(range(3),range(3),range(6),range(6),(1,-1),(1,-1)):
        for order in permutations(range(4)):
            yield syntax(o,c,a,b,p,q,order)
def reconstruct(roles,quantities,signs):
    """Feasibility from the predicted directions, never a corrected answer."""
    if type(signs)is not tuple or len(signs)!=4 or any(type(u)is not int or u not in (-1,1)for u in signs):
        return None
    d=dict(zip(roles,signs))
    if d.get(I.OPEN)!=1 or d.get(I.CLOSE)!=-1:return None
    s=tuple(-v*signs[-1]for v in signs[:-1])
    y=sum(a*b for a,b in zip(s,quantities))
    n=dict(zip(roles,(*quantities,y)))
    if min(n[I.NOON],n[I.LATE])<=0 or min(n[I.OPEN],n[I.CLOSE])<0:return None
    interim=n[I.OPEN]+d[I.NOON]*n[I.NOON]
    if interim<0 or interim+d[I.LATE]*n[I.LATE]!=n[I.CLOSE]:return None
    return dict(coefficients=s,answer=y)
def predict(text,bundle):
    """One frozen three-head ensemble -> local orientation product."""
    f=I.parse(text)
    if f is None:return None
    logits=np.mean([P.predict(model,v,[f.tokens])[1][0]for model,v in bundle],axis=0)
    if np.any(logits==0)or not np.isfinite(logits).all():return None
    return reconstruct(f.roles,f.quantities,tuple(int(np.sign(z))for z in logits))
def fingerprint(x):
    return sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def fit(arm):
    inputs,gold=train_view();bundle=[];traces=[]
    for seed in SEEDS:
        net,v,curve=P.fit(inputs,gold,arm,seed)
        state={k:sha256(a.detach().cpu().numpy().tobytes()).hexdigest()for k,a in net.state_dict().items()}
        traces.append(dict(seed=seed,state=fingerprint(state),vocab=fingerprint(v),loss=fingerprint(curve)))
        bundle.append((net,v))
    return bundle,traces
@torch.inference_mode()
def audit():
    texts=[];rows=[]
    for text,f in population():
        texts.append(text);rows.append(f)
    assert len(rows)==31104 and len({f.tokens for f in rows})==31104
    atoms={}
    for f in rows:
        for t,d in zip(f.tokens,f.directions):assert atoms.setdefault(t,d)==d
    assert len(atoms)==60
    ranks={x:i for i,x in enumerate(sorted(atoms))}
    which=torch.tensor([[ranks[t]for t in f.tokens]for f in rows])
    target=np.asarray([atoms[t]for t in sorted(atoms)])
    signs=np.asarray([f.directions for f in rows])
    gold=-signs[:,:3]*signs[:,3:]
    result={};states={}
    for arm in P.ARMS:
        with torch.inference_mode(False),torch.enable_grad():
            bundle,states[arm]=fit(arm)
        zs=[];hs=[];mins=[]
        for model,v in bundle:
            x,_=P.matrix([(t,)*4 for t in sorted(atoms)],arm,v)
            scores=model.node(x[:,0]).squeeze(-1)
            h=scores[which]
            z=P.latent(h)if arm!='direct'else model.direct(P.direct_features(h))
            zs.append(z.numpy());hs.append(h.numpy())
            mins.append(float((scores.numpy()*target).min()))
        z=np.mean(zs,0);h=np.mean(hs,0)
        assert np.isfinite(z).all()and np.isfinite(h).all()
        ties=np.sum((z==z.max(1)[:,None]).sum(1)>1)
        mode=np.asarray(P.ALL)[z.argmax(1)]
        orientation=np.sign(h).astype(int)
        projection=-orientation[:,:3]*orientation[:,3:]
        count=lambda a,b:int(np.all(a==b,axis=1).sum())
        result[arm]=dict(learned=count(mode,gold),projection=count(projection,gold),
            correct_orientations=count(orientation,signs),ties=int(ties),query=int((orientation[:,3]==signs[:,3]).sum()),
            minimum_signed_margins=mins,projection_disagreements=len(rows)-count(mode,projection))
        if arm in ('joint','direct'):
            # Exhaust reconstruction without consulting the grammar directions
            # at serving time. Include raw end-to-end single-item calls below.
            passed=0
            for f,guessed in zip(rows,orientation):
                output=reconstruct(f.roles,f.quantities,tuple(map(int,guessed)))
                passed+=output==dict(coefficients=I.coefficients(f),answer=I.feasible(f))
            result[arm]['reconstructed']=passed
            for i in range(0,len(texts),131):
                assert predict(texts[i],bundle)==I.solve(texts[i])
            examples(bundle)
    return dict(runtime=[platform.python_version(),torch.__version__,np.__version__],states=states,results=result,
                grammar=len(rows),atoms=len(atoms),ordered_atoms_sha=fingerprint(sorted(atoms)))
def examples(bundle):
    text='Mara started the day with 12 cards. At noon Mara gave Jon 8 cards. In the afternoon Jon sent 7 cards to Mara. How many cards did Mara have at the end of the day?'
    assert predict(text,bundle)==I.solve(text)==dict(coefficients=(1,-1,1),answer=11)
    for a,b in [('12','4'),('12','12.5'),('12','-12'),('12','8'),('12','1200000'),
                ('In the afternoon','At noon'),('end','start'),('gave Jon','traded with Jon'),
                ('Jon','Mara'),('did Mara','did Jon'),('7 cards','7 beads'),('Jon sent','Jane sent'),
                ('noon Mara','noon she'),('noon Mara','noon Carl'),('gave Jon','gave Jon 1 or'),
                ('How many','At dusk Jon gave Mara 1 cards. How many'),('At noon Mara gave Jon 8 cards. ','')]:
        assert predict(text.replace(a,b),bundle)is None and I.solve(text.replace(a,b))is None
    for bad in (None,True,[],{},42,'?','x'*700):assert predict(bad,bundle)is None
    for x in (2,4):
        question=f'Mara started the day with 12 cards. At noon Mara gave Jon 8 cards. Mara had {x} cards at the end of the day. How many cards did Jon give Mara in the afternoon?'
        assert predict(question,bundle)is None and I.solve(question)is None
    zero='Mara started the day with 11 cards. At noon Mara gave away 8 cards. In the afternoon Mara gave Jon 3 cards. How many cards did Mara have at the end of the day?'
    assert predict(zero,bundle)==I.solve(zero)==dict(coefficients=(1,-1,-1),answer=0)
def setup():
    if not __debug__:raise RuntimeError('verification assertions are required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--prompt');a=p.parse_args()
    setup()
    if a.prompt is None:print(json.dumps(audit(),indent=2))
    else:
        bundle,_=fit('direct')
        print(json.dumps(dict(projected=predict(a.prompt,bundle),deterministic=I.solve(a.prompt))))

