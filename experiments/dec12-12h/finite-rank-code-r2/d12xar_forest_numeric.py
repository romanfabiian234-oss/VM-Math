"""Distinguish a positive-state guard from the training generator's
unintended largest-root shortcut. This is a post-hoc challenge on exposed
developer wording, not a test set or a serving policy.
"""
import json,re,argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
from itertools import permutations
import torch,numpy as np
import d12xar_forest_learn as L
R=L.R;G=R.G;F=G.F
POLICIES=('signed','positive','maximum')
def interventions(rows,base):
    # Construct supervised counterfactuals by retaining all assignments
    # consistent with positive target counts for both graph alternatives.
    # No such filter is passed to the predictor.
    ids=[];xs=[];scopes=[];groups=[]
    for i in range(0,len(rows),4):
        a,b,c,d=rows[i:i+4]
        root=next(j for j,(k,s)in enumerate(a['forest'])if j==k)
        assert max(a['numbers'])==a['numbers'][root]
        n=0
        for j,x in enumerate([a['numbers']]+list(permutations(range(3,19,3),3))):
            if any(min(F.restore(r['forest'],x))<1 for r in (a,c)):continue
            if j:n+=1
            scope='original'if not j else 'largest'if max(x)==x[root]else'nonlargest'
            for k,row in enumerate((a,b,c,d)):
                seq=iter(x)
                text=re.sub(r'\d+',lambda _:str(next(seq)),row['text'])
                assert R.parse(text)==base[i+k][:3]+(x,base[i+k][4])
                assert F.query(row['coeff'],row['den'],x)is not None
                xs.append(x);ids.append(i+k)
            groups.append(i//4);scopes.append(scope)
        assert n
    return torch.tensor(ids),np.asarray(xs),np.asarray(scopes),np.asarray(groups)
def masks(raw,ids,xs,width):
    out=np.zeros((len(ids),width),dtype=np.bool_);large=out.copy()
    look=ids.numpy()
    for i,view in enumerate(raw):
        active=np.flatnonzero(look==i);values=xs[active]
        arg=values.argmax(1)
        for j,(_,f,c)in enumerate(R.chart(view[2])):
            B=np.array([F.restore(f,b)for b in np.eye(3,dtype=np.int64).tolist()])
            out[active,j]=(values@B>0).all(1)
            large[active,j]=[f[h][0]==h for h in arg]
    assert out.any(1).all()
    return torch.tensor(out),torch.tensor(large)
def read(folder,archive,inputs):
    p=folder/archive[0];assert sha256(p.read_bytes()).hexdigest()==archive[1]
    net=L.net(inputs)
    with np.load(p,allow_pickle=False)as z:
        net.load_state_dict({k:torch.tensor(z[k])for k in z.files},strict=True)
    return net.eval()
def evaluate(z,rows,pack,data):
    ids,xs,scope,groups,positive,large=data
    x,ptr,keys=pack
    target,goal,_=L.targets(rows)
    w,q=L.parts(z,ptr,keys)
    g=q.argmax(1)[ids]
    out={};base=None
    for name,allow in zip(POLICIES,(keys[ids]>=0,positive,large)):
        ww=w[ids].masked_fill(~allow,-torch.inf)
        legal=allow.any(1)
        p=torch.zeros(len(ids),L.K)
        p.scatter_add_(1,keys[ids].clamp_min(0),torch.nan_to_num(ww.softmax(1)))
        pred=p.argmax(1).masked_fill(~legal,-1)
        exact=((pred==target[ids])&(g==goal[ids])).view(-1,4).numpy()
        assigned=pred.view(-1,4).numpy()
        origin=assigned[scope=='original']
        if name=='signed':
            base=exact
            assert (origin[groups]==assigned).all()
        scores={}
        for sub in ('original','largest','nonlargest','all_legal_alts'):
            idx=(scope==sub)if sub!='all_legal_alts'else(scope!='original')
            subset=groups[idx];both=exact[idx].all(1);old=base[idx].all(1)
            present=set(subset.tolist())
            failed=set(subset[~both].tolist())
            changed=set(subset[(assigned[idx]!=origin[subset]).any(1)].tolist())
            scores[sub]=dict(quartets=int(idx.sum()),groups=len(present),all4=int(both.sum()),
                exact=int(exact[idx].sum()),stable_all4=len(present-failed),any_answer_function_changed=len(changed),
                gains=int((both&~old).sum()),losses=int((old&~both).sum()),
                changing_rows=int((assigned[idx]!=origin[subset]).sum()),refusal=int((assigned[idx]<0).sum()))
        out[name]=scores
    return out
def run(d):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    train,dev=G.split();assert F.fingerprint((train,dev))==L.PIN
    cert=json.loads((d/'d12xar-forest-learn.json').read_bytes())
    assert cert['inputs']==L.PIN
    fit=[R.parse(r['text'])for r in train];vocab=L.vocabulary(fit,'pos')
    mat=L.encode(fit,vocab,'pos')[0];y=L.targets(train);tests={}
    for name,rows in dev.items():
        raw=[R.parse(r['text'])for r in rows]
        pack=L.encode(raw,vocab,'pos');x,ptr,keys=pack
        ids,xs,scope,groups=interventions(rows,raw)
        positive,large=masks(raw,ids,xs,keys.shape[1]);data=ids,xs,scope,groups,positive,large
        reports={}
        for arm in ['nearest','joint','role','whole']:
            group=[]
            for j,seed in enumerate(L.SEEDS if arm!='nearest'else [0]):
                if seed:
                    fname=f'd12xar-forest-{arm}-{seed}.private.npz'
                    model=read(d,(fname,cert['archives'][fname]),len(vocab))
                    z=model(x).detach()
                    previous=cert['metrics'][arm][j][name]
                else:
                    z=L.nearest(mat,y,x)
                    previous=cert['metrics'][arm][name]
                metric=L.metric(L.predict(z,ptr,keys),rows)
                assert metric==previous
                re=evaluate(z,rows,pack,data)
                assert re['signed']['original']['all4']==previous['all4']
                group.append(re)
            reports[arm]=group
        tests[name]=reports
    return dict(route='legal_number_generalization',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
       inputs=L.PIN,stats=tests,
       limits='Original wording reused, no refit. Every alternative changes just three numbers; labels unchanged and all four examples retain positive ground truth. Maximum is deliberately privileged by original generation, not a valid mathematical rule. Counts conditional on visible grammar, not independent samples. Stable_all4 requires both goals and both graph structures on EVERY alternative within a wording group.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--threads',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    result=run(a.out.parent)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)
