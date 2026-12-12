"""Reachability, not an achievable accuracy: expose which old legal paths
can win under ANY uniform additive action-specific correction.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,argparse
import d12xar_terminal_shape as S
K=S.K;D=K.D;U=K.U;B=K.B;np=K.np;H=K.H
def bucket(n,z,x,p):
    ordered=np.argsort(-z,kind='stable')
    reach=defaultdict(dict)
    found=[]
    for j in ordered:
        q=B.lattice(n)[int(j)]
        y=B.runplan(x,q)
        if y is None:continue
        good=B.ext.key(q)==B.ext.key(p)
        u=q[3];v=q[4];coarse=D.LAST[v]
        for tag,k in (('old',0),('last',coarse),('oriented_last',v),('first',u),('pair',(u,v)),('shape',S.shape(q)),('pair_coarse',(u,coarse))):
            reach[tag].setdefault(k,good)
        if good:found.append(j)
    assert found
    return reach
def run(src,d):
    K.J.setup();T,A,L=U.read(src);f,g,_=U.groups(T,A)
    upper=Counter();effects=defaultdict(Counter);compare=defaultdict(Counter)
    for k in range(3):
        test=[r for r,j in zip(T,f)if j==k and r[4]is None]
        baseline=K.baseline(d,k,test);old,ref=S.recover(d,k)
        for i,((t,p,x,y,_),z)in enumerate(zip(test,baseline,strict=True)):
            n=len(x);reach=bucket(n,z,x,p);root=D.possible(n,p)
            for name,choices in reach.items():upper[name]+=any(choices.values())
            assert reach['old'][0]==(B.ext.key(U.decode(x,z[None,:])[0])==B.ext.key(p))
            access=any(reach['last'].values())
            feats={}
            for a in K.ARMS:
                w=old[a+'_output'][i];category=int(w.argmax());correct=category in root
                column=w[S.plans(n)[1]]
                vote=U.standard(column)
                q,_=U.decode(x,(z+K.VOTE*vote)[None,:])
                hit=B.ext.key(q)==B.ext.key(p);oldhit=reach['old'][0]
                if hit:assert reach['last'][D.LAST[q[4]]]
                flag=reach['last'][category]if category in reach['last']else False
                effects[a].update(correct_endpoint=correct,reachable=access,correct_but_unreachable=correct and not access,
                     correct_reaches=flag,correct_reaches_missed=flag and not hit,
                     correct_not_reaches_hit=correct and not flag and hit,
                     exact=hit,rescues=hit and not oldhit,losses=oldhit and not hit)
                feats[a]=(correct,hit,flag)
            for a in ('repeat','original','shuffle'):
                cu,hu,ru=feats['endpoint'];ca,ha,ra=feats[a]
                compare[a].update(language_gain=cu and not ca,language_loss=ca and not cu,
                    language_gain_reachable=cu and not ca and access,language_loss_reachable=ca and not cu and access,
                    attainable_gain=ru and not ra,attainable_loss=ra and not ru,
                    exact_gain=hu and not ha,exact_loss=ha and not hu,
                    language_gain_also_exact_gain=cu and not ca and hu and not ha,
                    language_loss_also_exact_loss=ca and not cu and ha and not hu)
        K.P.matrix.cache_clear()
    assert upper['old']==185 and effects['endpoint']['exact']==194 and effects['repeat']['exact']==195
    assert all(upper['old']<=n<=len(T)for n in upper.values())
    return dict(route='action_additive_ceiling',source_sha=H.digest(Path(__file__)),upper=upper,
        effects=dict(effects),endpoint_vs=dict(compare),
        limits='For a finite legal score vector with deterministic tie order: all paths in a category receive an identical additive shift, so only its best legal path can win. Any such winner can be forced by giving that category a sufficiently large score. The count is an oracle over row-specific categories, not a model score or a causal claim. Exact arithmetic and grouping fixed, TRAIN only. Definition assumes exact addition without floating point order changes within category; actual winners checked against the claimed successful buckets.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();result=run(a.train,a.out.parent)
    with a.out.open('x')as f:json.dump(result,f,sort_keys=True,indent=2)
