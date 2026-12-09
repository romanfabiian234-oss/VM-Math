"""Build exact replay-labelled obligations for proof scheduling, not theorem truth labels."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from pathlib import Path
from audit_metamath_replay_v293 import read,verify,ProofError
from audit_metamath_segment_search_v296 import H,action_sets
from audit_metamath_registry_v297 import state_windows,visible
from audit_metamath_backward_v298 import pooltypes,obligations,edge
from audit_metamath_structural_v300 import Structural
from experiment_queue import atomic
FIT={13,14};HOLD={15,16}
def sim(a,b):
    p,q=set(a),set(b)
    return len(p&q)/max(1,len(p|q))
def dataset(p):
    s=Structural();lim=defaultdict(Counter);rows=[];seen=defaultdict(set)
    def collect(n,kind,proof,g,m,active,hmap,ass,vs,dv):
        x=int(H(n)[:6],16)%64
        if x not in FIT|HOLD or int(sha256(n.encode()).hexdigest()[:4],16)%64 in (0,1,2):return
        c=lim[kind];group='fit' if x in FIT else 'held'
        if c[group+' attempted']>=250:return
        c[group+' attempted']+=1
        t=[]
        try:verify(proof,g,m,set(active),hmap,ass,vs,dv,trace=t)
        except ProofError as e:c['source '+str(e)]+=1;return
        for _,k,j,_,_,need in state_windows(n,t,active,hmap):
            goal=t[k][1];facts=visible(n,t,active,hmap,k,j,need)
            if not facts:continue
            h=H(tuple('@' if z in vs else z for z in goal))
            if h in seen[kind,group]:continue
            seen[kind,group].add(h)
            ty=pooltypes(t,active,hmap,j)
            if len(ty)>260:c['type cap']+=1;break
            s.extend(ass,hmap)
            final=s.top(goal,facts,vs)
            miss,direct,_=obligations(goal,facts,ty,final,hmap,ass,vs,dv)
            if direct:c[group+' direct shortcut']+=1;break
            if len(miss)<2:c[group+' no comparison']+=1;break
            # Priority sources are fixed and label-free. Cross-arm pool shared.
            one=sorted(miss,key=lambda q:(len(q),q))[:4]
            two=sorted(miss,key=lambda q:(-sim(q,goal),len(q),q))[:4]
            choices=sorted(set(one+two),key=lambda x:H((n,x)))
            candidates=[]
            for x in choices:
                pick=s.top(x,facts,vs);q,cap=action_sets(facts,ty,pick,hmap,ass,vs,dv,x)
                status='capped' if cap else 'no completion in supplied budget'
                if x in q:
                    name,args,z=miss[x]
                    assert all(y in facts|{x} for y in args)
                    assert edge(name,ass,hmap,args,z,vs,dv)==goal
                    status='verified two-action'
                candidates.append((x,status))
            c[group+' candidate roots']+=1
            rows.append(dict(group=group,kind=kind,root=H(n),template=h,goal=goal,facts=sorted(facts),candidate=candidates))
            break
    d=read(p,inspector=collect)
    block={(r['kind'],r['template']) for r in rows if r['group']=='fit'}
    panel=[r for r in rows if r['group']=='fit' or (r['kind'],r['template']) not in block]
    return panel,lim,d['source_sha256'],len(rows)-len(panel)
def summarize(rows):
    s=defaultdict(Counter)
    for r in rows:
        p=r['candidate'];g=r['goal'];f=r['facts']
        k=r['group']+'/'+r['kind'];a=s[k]
        yes=sum(st=='verified two-action' for _,st in p)
        no=sum(st=='no completion in supplied budget' for _,st in p)
        cap=len(p)-yes-no;a['roots']+=1;a['has verified solution']+=bool(yes)
        a['verified with matched unsuccessful alternative']+=bool(yes and no)
        a['unresolved candidate budgets']+=cap;a['protocol candidate attempts']+=len(p)
        for name,fn in [('shortest',lambda x:(len(x),x)),('goal',lambda x:(-sim(x,g),len(x),x)),
                        ('context',lambda x:(-max(sim(x,y) for y in f),len(x),x))]:
            pp=sorted(p,key=lambda q:fn(q[0]))
            for k in (1,2):
                a[name+' top'+str(k)]+=any(q[1]=='verified two-action' for q in pp[:k])
    return {k:dict(v) for k,v in s.items()}
def run(a):
    panel,c,sha,drop=dataset(a.source);metrics=summarize(panel)
    by=lambda z:sum(v['verified with matched unsuccessful alternative'] for k,v in metrics.items() if k.startswith(z+'/'))
    # Raw internal panel not public; only exact opaque IDs/seals + aggregate counts in receipts.
    atomic(a.panel,dict(source_sha256=sha,rows=panel))
    return dict(scope='frozen exact two-step obligations, all selected candidates checked symmetrically; budget misses not false theorems',
      coverage={k:dict(v) for k,v in c.items()},results=metrics,source_sha256=sha,
      removed_goal_templates=drop,panel_seal=H(sorted((r['group'],r['root'],r['template']) for r in panel)),
      fit_candidate_roots=by('fit'),held_candidate_roots=by('held'),
      fit_admitted=False,volume_only=by('fit')>=40 and by('held')>=25)
def check():
    rows=[dict(group='fit',kind='other',candidate=[(('a',),'verified two-action'),(('b',),'no completion in supplied budget')],
       goal=('a',),facts=(('b',),))]
    z=summarize(rows)['fit/other']
    assert z['verified with matched unsuccessful alternative']==1 and z['context top1']==0 and z['goal top1']==1
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('source','out','panel'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--threads',type=int,choices=(1,),required=True);a=p.parse_args();check();atomic(a.out,run(a))
