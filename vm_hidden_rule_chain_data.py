"""Independent OOD fixed-program chains with exact offline traces.

Runtime should receive only initial and steps. Target trajectories and
reference functions here are authored evaluation machinery, never a fallback.
Offset input coordinates stay within [-2,2]; only the carried state can escape.
"""
from collections import Counter
from itertools import product
from random import Random

from audit_hidden_rule_induction_reference import evaluate_rule
from vm_hidden_rule_program_data import GUARDS

SEED=71590121
DEPTHS=(2,4,8,16)
CLASSES=('bounded','wide')
_OFFSETS=tuple(product(range(-2,3),repeat=2))


def _local_atoms(g, state, x, y):
    i,j,k,subtract,use_zero,relation=GUARDS[g]
    t=(state,x,y)
    a,b,c=t[i],t[j],t[k]
    p=a-b if subtract else a+b
    q=0 if use_zero else c
    gate=(p<q) if relation==0 else (p<=q) if relation==1 else (p==q)
    return gate,(a+c,a-c,b+c,b-c,b-a,c+1,1-c,a-1)


def _reference(program, t):
    g,l,r=program
    i,j,k,minus,use_zero,relation=GUARDS[g]
    spec=(i,j,k,'-' if minus else '+','zero' if use_zero else 'third',
          ('lt','le','eq')[relation],l,r)
    return evaluate_rule(spec,t)


def _choose(before, after, desired, rng):
    offsets=list(_OFFSETS)
    guards=list(range(len(GUARDS)))
    rng.shuffle(offsets);rng.shuffle(guards)
    for x,y in offsets:
        for g in guards:
            gate,out=_local_atoms(g,before,x,y)
            if gate!=desired:
                continue
            # Both arms explicitly depend on the carried state; the other
            # arm produces a different value at this point, so a wrong
            # comparison is observable even with otherwise exact arithmetic.
            _,at0=_local_atoms(g,0,x,y)
            _,at1=_local_atoms(g,1,x,y)
            live=[i for i,(a,b) in enumerate(zip(at0,at1,strict=True)) if a!=b]
            good=[a for a in live if out[a]==after]
            bad=[a for a in live if out[a]!=after]
            if not good or not bad:
                continue
            winner=rng.choice(good);other=rng.choice(bad)
            l,r=(winner,other) if gate else (other,winner)
            assert _reference((g,l,r),(before,x,y))==after
            assert _reference((g,r,l),(before,x,y))!=after
            return dict(guard=g,true_arm=l,false_arm=r,operands=[x,y]),gate
    raise RuntimeError((before,after,desired))


def _authored_path(depth, cls, family):
    if cls=='bounded':
        if family==0:
            initial=2; path=(-2,1,-1,0,2,-1,1,0)
            name='sign_flip_without_escape'
        elif family==1:
            initial=5;path=(3,1,-1,-3,-1,1,3,5)
            name='subtract_then_cancel'
        elif family==2:
            initial=7;path=(5,7,6,4,6,7,5,7)
            name='near_boundary_recurrence'
        else:
            initial=0;path=(-2,0,2,0,-1,1,-1,0)
            name='return_to_zero'
        return name,[initial]+[path[i%len(path)] for i in range(depth)]
    if family in (0,1):
        sign=1 if family==0 else -1
        mag=7
        result=[sign*mag]
        for _ in range(depth):
            mag=29 if mag==31 else mag+2
            result.append(sign*mag)
        return ('positive_escape' if sign>0 else 'negative_escape'),result
    if family==2:
        mag=[7+2*min(i,depth-i) for i in range(depth+1)]
        return 'escape_then_return',mag
    states=[(-1 if i%2==0 else 1)*(7+2*min(i,depth-i)) for i in range(depth+1)]
    return 'signed_escape_then_return',states


def fixture_rows(seed=SEED):
    """Exactly four original cases per fixed depth and reachability class."""
    if type(seed) is not int:
        raise ValueError('seed must be an integer')
    out=[]
    for d in DEPTHS:
        for ci,cls in enumerate(CLASSES):
            for f in range(4):
                family,path=_authored_path(d,cls,f)
                rng=Random(seed ^ (65537*d+127*ci+17*f))
                steps=[];trace=[]
                for i,(a,b) in enumerate(zip(path[:-1],path[1:],strict=True)):
                    desired=bool((i+f+ci)%2)
                    step,gate=_choose(a,b,desired,rng)
                    steps.append(step)
                    trace.append(dict(before=a,after=b,branch=gate))
                ident=f'hidden-rule-chain-{d:02}-{cls}-{f+1}'
                out.append(dict(id=ident,parent=ident,family=family,depth=d,state_class=cls,
                    initial=path[0],steps=steps,trace=trace,final=path[-1]))
    validate(out)
    return out


def validate(rows):
    """Exact offline verification of public programs and every stored state."""
    from vm_hidden_rule_program_data import execute
    assert len(rows)==32 and len({r['id'] for r in rows})==32
    cells=Counter()
    programs=set()
    for r in rows:
        d,cls=r['depth'],r['state_class']
        cells[d,cls]+=1
        assert len(r['steps'])==len(r['trace'])==d
        trace=r['trace']
        before=r['initial']
        peak=abs(before)
        assert peak<=7
        branch_counts=Counter()
        path_key=(before,tuple((p['guard'],p['true_arm'],p['false_arm'],*p['operands'])
                               for p in r['steps']))
        assert path_key not in programs
        programs.add(path_key)
        for s,z in zip(r['steps'],trace,strict=True):
            xyz=(before,*s['operands'])
            assert all(-2<=v<=2 for v in xyz[1:])
            ids=(s['guard'],s['true_arm'],s['false_arm'])
            assert ids[1]!=ids[2]
            result=_reference(ids,xyz)
            if -2<=before<=2:
                assert execute(ids,xyz)==result
            gate,_=_local_atoms(ids[0],*xyz)
            assert z==dict(before=before,after=result,branch=gate)
            branch_counts[gate]+=1
            before=result
            peak=max(peak,abs(before))
        assert before==r['final'] and set(branch_counts)=={True,False}
        assert peak<=31 and (peak>7)==(cls=='wide')
    assert cells=={(d,c):4 for d in DEPTHS for c in CLASSES}
    return dict(cases=len(rows),depth_class=sorted((d,c,n) for (d,c),n in cells.items()))
