"""Paired compositional probe with triple measurements.

Training: depth at most one only. Evaluation: change a single name on a
leaf relation from the root to another child or vice versa, thus crossing
from a fork to a previously unseen chain shape without changing the
order, numbers, any other words, or the goal. Goal order is paired too.
This probes controlled grammar, not human natural-language performance.
"""
from pathlib import Path
from hashlib import sha256
from itertools import permutations
from collections import Counter,defaultdict
import json,re,random,argparse
import d12xar_forest as F
NAMES=('Rosa','Tara','Owen','Abby','Esra','Kelly')
DEV=('Pavel','Belle','Deb','Jo','Marcus','Ivo')
def sentence(actor,other,x,s,mode,style,w):
    rel='more'if s==1 else 'fewer'
    high='higher'if s==1 else 'lower'
    diff='above'if s==1 else 'below'
    opts=[
      [
        '{a} collected {x} {w}.',
        '{a} counted {x} {w}, according to {b}.',
        '{b} reports that {a} collected {x} {w}.',
        '{a} collected {x} {r} {w} than {b}.',
        'Compared with {b}, {a} collected {x} {r} {w}.',
        'In contrast to {b}, {a} had a count {x} {h}.',
        '{a} had a count {x} {h} than {b}.',
        '{b} was the reference for {a}, who had {x} {r} {w}.',
        '{a} had {x} {w}, as {b} reported.',
        'According to {b}, {a} had {x} {w}.',
        '{a}, compared with {b}, collected {x} {r} {w}.',
        '{a}, unlike {b}, had a final count of {x} {w}.',
      ],
      [
        '{a} brought {x} {w}.',
        '{a} brought {x} {w}, as {b} reports.',
        '{b} reported that {a} brought {x} {w}.',
        '{a} brought {x} {r} {w} than {b}.',
        'Compared to {b}, {a} brought {x} {r} {w}.',
        'In comparison with {b}, the count of {a} was {x} {h}.',
        'The count for {a} was {x} {h} than that for {b}.',
        'Taking {b} as the reference, {a} brought {x} {r} {w}.',
        '{a} brought {x} {w}, according to {b}.',
        'As {b} reported, {a} brought {x} {w}.',
        '{a}, compared to {b}, brought {x} {r} {w}.',
        '{a} brought exactly {x} {w} in the presence of {b}.',
      ],
      [
        'For {a} the tally is {x} {w}.',
        'For {a} the tally is {x} {w} by the reckoning of {b}.',
        'As stated by {b}, the tally for {a} is {x} {w}.',
        'The tally for {a} stands {x} {w} {d} that of {b}.',
        'Using the tally for {b} as a baseline, {a} is {x} {w} {d} it.',
        'Relative to the tally of {b}, the reading for {a} is {x} {d} it.',
        '{a} recorded {x} {w} {d} the tally of {b}.',
        'With {b} as a baseline, {a} recorded {x} {r} {w}.',
        '{a} recorded {x} {w} in front of {b}.',
        'As witnessed by {b}, {a} recorded {x} {w}.',
        '{a}, relative to {b}, recorded {x} {r} {w}.',
        'For {a}, a value of {x} {w} was confirmed by {b}.',
      ]
    ]
    return opts[style][mode].format(a=actor,b=other,x=x,r=rel,h=high,d=diff,w=w)
# Root statements may mention a second unrelated witness. Neither role
# order nor number of capitalized names alone identifies the relation.
ABS=(0,1,2,8,9,11)
REL=(3,4,5,6,7,10)
BACK=(2,4,5,7,9)
def goal(q,style,d):
    a,b=('average','total')if d==3 else('total','average')
    return [
      ['What is the {a} of the three counts?', 'Find the {a} rather than the {b}.',
       'Do not give the {b}, give the {a}.','Report the {a}, not the {b}.'],
      ['What is their {a}?','Please find their {a} rather than their {b}.',
       'Do not report their {b}, report their {a}.','Give their {a}, not their {b}.'],
      ['Compute the {a} over all three participants.', 'Choose the {a} instead of the {b}.',
       'Ignore the {b} and provide the {a}.','I need the {a}; skip the {b}.'],
    ][style][q].format(a=a,b=b)
def row(f,options,d):
    names,x,modes,reference,q,w,style,first=options
    t=[];role=[]
    for i,(j,s)in enumerate(f):
        a=names[i];b=names[j if i!=j else reference[i]]
        t.append(sentence(a,b,x[i],s,modes[i],style,w))
        role.append((int(modes[i]in BACK),0 if j==i else s))
    t.insert(0 if first else len(t),goal(q,style,d))
    counts=F.restore(f,x)
    assert min(counts)>0 and sum(counts)%d==0
    return dict(text=' '.join(t),forest=f,coeff=F.weights(f),den=d,roles=tuple(role),counts=counts,
        numbers=x,owners=tuple(names),y=sum(counts)//d)
def options(f,rng,style,dev):
    names=rng.sample(DEV if dev else NAMES,3)
    x=tuple((69 if j==i else 6)+3*i for i,(j,s)in enumerate(f))
    modes=[rng.choice(ABS if i==j else REL)for i,(j,s)in enumerate(f)]
    reference=[(i+rng.choice((1,2)))%3 for i in range(3)]
    return names,x,modes,reference,rng.randrange(4),rng.choice(('beads','chips','pins')if dev else ('cards','shells','coins','rings')),style,bool(rng.randrange(2))
def split():
    rng=random.Random(172831)
    tr=[];dev={'lexical':[],'rephrased':[],'shift':[]}
    for f in F.trees():
        lengths=[len(F.ancestors(f,i)) for i in range(3)]
        if max(lengths)<3:
            for _ in range(24):
                cfg=options(f,rng,0,False)
                tr.extend(row(f,cfg,d)for d in (1,3))
        else:
            leaf=lengths.index(3);root=lengths.index(1)
            g=tuple((root,s)if i==leaf else(j,s)for i,(j,s)in enumerate(f))
            for style,l in enumerate(dev.values()):
                for _ in range(4):
                    cfg=options(f,rng,style,True)
                    l.extend(row(h,cfg,d)for h in (f,g)for d in (1,3))
    return tr,dev
def anonymize(s,names,goals=False):
    words=s.split()
    s=re.sub(r'\b(?:'+('|'.join(names))+r')\b','name',s)
    s=re.sub(r'\d+','N',s)
    if goals:s=re.sub(r'\b(?:average|total)\b','target',s)
    return s
def key(r):
    return r['coeff'],r['den']
def audit():
    tr,dev=split();stats={}
    assert len(tr)==1200 and len({key(r)for r in tr})==44
    for name,rows in dev.items():
        n=0;an=0;no_goal=0;answer=0
        for i in range(0,len(rows),4):
            chain,cm,fork,fm=rows[i:i+4]
            assert not {key(chain),key(cm)}&{key(j)for j in tr}
            assert len({key(r)for r in (chain,cm,fork,fm)})==4
            assert len({r['numbers']for r in (chain,cm,fork,fm)})==1
            assert all(F.query(r['coeff'],r['den'],r['numbers'])==r['y']for r in rows[i:i+4])
            for a,b in ((chain,fork),(cm,fm)):
                assert sum(u!=v for u,v in zip(a['text'].split(),b['text'].split(),strict=True))==1
                assert anonymize(a['text'],DEV)==anonymize(b['text'],DEV)
                an+=1;answer+=(a['y']!=b['y'])
            assert len({anonymize(r['text'],DEV,True)for r in rows[i:i+4]})==1
            if Counter(chain['text'].split())==Counter(cm['text'].split()):no_goal+=1
            n+=1
        stats[name]=dict(groups=n,masked_collisions=an,numeric_distinct=answer,bag_goal_twins=no_goal,novel_chain_classes=len({key(r)for r in rows}-{key(r)for r in tr}))
    return dict(route='synthetic_measurement_tree_contrast',source_sha=sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=F.fingerprint((tr,dev)),train=len(tr),distinct_train=len({r['text']for r in tr}),stats=stats,
        scope='Raw template diagnostics. Sibling fork is familiar shape; every chain is an unseen function. Group ownership contrasts differ only in one actor. No generalization to natural questions or held claim.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,required=True)
    a=p.parse_args();result=audit()
    with a.out.open('x')as fo:json.dump(result,fo,indent=2,sort_keys=True)

