"""Replay selected actions on fresh roots with frozen models; no cached outcome scores."""
import argparse,json
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
import torch
from torch import nn
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_registry_v297 import state_windows,visible
from audit_metamath_backward_v298 import obligations,edge,pooltypes
from audit_metamath_structural_v300 import Structural
from audit_metamath_allocation_panel_v301 import sim
from train_metamath_allocation_v302 import feats
from experiment_queue import atomic
ACTUAL=('ordered-83','ordered-137','shuffled-83','shuffled-137')
def run(a):
    torch.set_num_threads(a.threads)
    marks={}
    for tag in ACTUAL:
        prefix=a.states/('v302-metamath-'+tag)
        h=json.loads(prefix.with_suffix('.json').read_text())
        w=prefix.with_suffix('.pt');digest=sha256(w.read_bytes()).hexdigest()
        assert digest==h['weights_sha'] and h['panel_seal']==a.seal
        net=nn.Sequential(nn.Linear(39,40),nn.Tanh(),nn.Linear(40,1))
        net.load_state_dict(torch.load(w,map_location='cpu',weights_only=True));marks[tag]=(net.eval(),digest)
    old=json.loads(a.panel.read_text())['rows']
    assert H(sorted((z['group'],z['root'],z['template']) for z in old))==a.seal
    blocked={x['root'] for x in old};oldsk={(x['kind'],x['template']) for x in old}
    s=Structural();counts=defaultdict(Counter);scores=defaultdict(Counter);held=defaultdict(set)
    def consume(n,k,proof,rawgoal,m,active,hmap,ass,vs,dv):
        r=int(H(n)[:6],16)%64
        if r not in (17,18) or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2) or H(n) in blocked:return
        c=counts[k]
        if c['checked roots']>=240:return
        c['checked roots']+=1
        t=[]
        try:verify(proof,rawgoal,m,set(active),hmap,ass,vs,dv,trace=t)
        except ProofError as e:c['source '+str(e)]+=1;return
        for _,j,start,_,_,need in state_windows(n,t,active,hmap):
            g=t[j][1];prev=visible(n,t,active,hmap,j,start,need)
            if not prev:continue
            sk=H(tuple('@' if z in vs else z for z in g))
            if (k,sk) in oldsk or sk in held[k]:c['old or repeated template']+=1;continue
            held[k].add(sk)
            ty=pooltypes(t,active,hmap,start)
            if len(ty)>260:c['type cap']+=1;break
            s.extend(ass,hmap); top=s.top(g,prev,vs)
            miss,one,cap=obligations(g,prev,ty,top,hmap,ass,vs,dv)
            if one:c['one-step direct']+=1;break
            if len(miss)<2:c['fewer than two candidates']+=1;break
            c['policy eval roots']+=1
            p=sorted(miss,key=lambda x:(len(x),x))[:4]
            q=sorted(miss,key=lambda x:(-sim(x,g),len(x),x))[:4]
            cs=sorted(set(p+q),key=lambda x:H((n,x)))
            order={'context':sorted(range(len(cs)),key=lambda i:(-max(sim(cs[i],v) for v in prev),len(cs[i]),cs[i]))}
            fixedfacts=tuple(sorted(prev))
            with torch.no_grad():
                a={mode:torch.tensor([feats(fixedfacts,g,x,mode) for x in cs]) for mode in ('ordered','shuffled')}
                for tag,(f,d) in marks.items():
                    z=f(a[tag.split('-')[0]]).squeeze(-1).tolist()
                    order[tag]=sorted(range(len(z)),key=lambda i:(-z[i],i))
            for method,ix in order.items():
                sc=scores[k+'/'+method];sc['roots']+=1
                for budget,i in enumerate(ix[:2],1):
                    q=cs[i];sc['actual attempts']+=1
                    acts,capped=action_sets(prev,ty,s.top(q,prev,vs),hmap,ass,vs,dv,q)
                    sc['attempts hit cap']+=int(capped)
                    if q not in acts:continue
                    last,pp,b=miss[q]
                    assert all(x in prev|{q} for x in pp)
                    assert edge(last,ass,hmap,pp,b,vs,dv)==g
                    sc['live exact top1']+=int(budget==1);sc['live exact top2']+=1
                    break
            break
    p=read(a.source,inspector=consume)
    totals=defaultdict(Counter)
    for k,v in scores.items():totals[k.split('/')[1]].update(v)
    return dict(scope='fresh matched policy comparison, actual exact replay with 1/2 attempts, relative to fixed visible candidates',
        totals={k:dict(v) for k,v in totals.items()},scores={k:dict(v) for k,v in scores.items()},
        coverage={k:dict(v) for k,v in counts.items()},source_sha256=p['source_sha256'],
        original_panel_seal=a.seal,held_templates=H(sorted((k,h) for k,seen in held.items() for h in seen)),
        checkpoint_sha={k:d for k,(_,d) in marks.items()},adopted=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out','states','panel'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--seal',required=True);p.add_argument('--threads',type=int,choices=(1,),required=True)
    a=p.parse_args();atomic(a.out,run(a))
