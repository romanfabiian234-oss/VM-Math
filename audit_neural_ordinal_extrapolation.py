"""Offline ordinal atom extrapolation; does not execute whole hidden rules."""
import argparse
from hashlib import sha256
from itertools import islice, permutations, product
import json
from pathlib import Path
from random import Random
from time import perf_counter, process_time

import torch
from torch.nn.functional import softplus

from train_neural_hidden_rule_ordinal_atoms import load_model
from vm_hidden_rule_program_data import GUARDS

RADII=(4,8,16,32)
TARGETED=(64,128,256)
BLOCK=2048


def shell(radius):
    """Disjoint faces by the first coordinate with maximal absolute value."""
    outer=range(-radius,radius+1)
    inner=range(1-radius,radius)
    for axis in range(3):
        for sign in (-1,1):
            ranges=[inner if j<axis else (sign*radius,) if j==axis else outer for j in range(3)]
            yield from product(*ranges)


def targeted(radius):
    """Deterministic non-exhaustive large inputs on and near comparisons."""
    rng=Random(51312339+radius)
    pts=set()
    for sign,u,skip in product((-1,1),(False,True),(-1,0,1)):
        x=sign*radius
        for _ in range(14):
            # Third-input comparisons: lhs minus rhs is exactly skip.
            y=rng.randrange(-radius+2,radius-1)
            z=(x-y if u else x+y)-skip
            if -radius<=z<=radius:
                pts.update(permutations((x,y,z)))
        # RHS-zero comparisons, exact threshold points kept on the shell.
        y=(x-skip) if u else (skip-x)
        if -radius<=y<=radius:
            z=rng.choice((-radius,-2,0,2,radius))
            pts.update(permutations((x,y,z)))
    assert pts and all(max(map(abs,p))==radius for p in pts)
    return sorted(pts)


def hidden_atoms(model, points):
    """Return learned float32 guard logits and unclipped real latent centers."""
    ordered=points[:,model.roles].to(model.guard_affine.weight.dtype)
    role,op,rhs,relation=model.guards.unbind(1)
    x=ordered[:,role]
    lg=model.guard_affine(op)
    rg=model.right_affine(rhs)
    margin=(x[...,:2]*lg[:,:2]).sum(-1)+lg[:,2]
    margin=margin+x[...,2]*rg[:,0]+rg[:,1]
    relative=margin-model.threshold_center[relation]
    abs_smooth=(relative.square()+1e-4).sqrt()
    g=torch.where(relation==2,softplus(model.threshold_width[relation])-abs_smooth,relative)
    g=g*(softplus(model.guard_scale[relation])+.05)
    literal=ordered.new_tensor([1,-1])[None,None,:]
    operands=torch.cat((ordered,literal.expand(len(points),ordered.shape[1],-1)),-1)
    x1,x2,arm_op=model.arms.unbind(1)
    a=model.value_affine(arm_op)
    centers=operands[...,x1]*a[:,0]+operands[...,x2]*a[:,1]+a[:,2]
    return g,centers[:,role],softplus(model.ordinal_scale[arm_op])+.05


def independent_truth(points):
    """Fixed exact integer grammar labels, independent of learned tensors."""
    indices=torch.tensor([g[:3] for g in GUARDS],dtype=torch.long)
    x=points[:,indices]
    a,b,c=x.unbind(-1)
    minus=torch.tensor([g[3] for g in GUARDS])
    zero=torch.tensor([g[4] for g in GUARDS])
    kind=torch.tensor([g[5] for g in GUARDS])
    margin=torch.where(minus,a-b,a+b)-torch.where(zero,0,c)
    flags=torch.where(kind==0,margin<0,torch.where(kind==1,margin<=0,margin==0))
    values=torch.stack((a+c,a-c,b+c,b-c,b-a,c+1,1-c,a-1),-1)
    return flags,values,margin,kind


def decode(centers,cap):
    """Nearest integer, exact tie toward lower class (ascending argmax)."""
    rounded=torch.ceil(centers-.5).to(torch.int64)
    return rounded.clamp(min=-cap,max=cap),rounded


def forward_spot(model):
    points=torch.tensor([(0,0,0),(-2,2,-2),(2,-2,1),
                         (3,-2,0),(-3,1,2),(4,0,-2),(-4,3,-2)],dtype=torch.long)
    left,old_logits=model(points)
    right,z,scale=hidden_atoms(model,points)
    original=-(z[...,None]-model.centers).square()*scale[:,None]
    old=old_logits.argmax(-1)+int(model.centers[0])
    new,_=decode(z,int(model.centers[-1]))
    assert torch.equal(left,right)
    assert torch.equal(old_logits,original)
    assert torch.equal(old,new)
    return dict(points=len(points),guard_logits_match=True,value_logits_match=True,
                nearest_vs_original_argmax_match=True)


def measure(model,stream,radius,exhaustive):
    st=perf_counter();ct=process_time()
    cursor=iter(stream)
    totals=dict(points=0,guard_total=0,guard_exact=0,value_total=0,value_exact=0,
                all_atoms_exact_points=0,latent_rounded_outside_cap=0,
                equality_margin0_total=0,equality_margin0_exact=0,
                order_margin0_total=0,order_margin0_exact=0,
                margin1_total=0,margin1_exact=0)
    max_error=0.0
    max_bad=0
    by_relation={key:[0,0] for key in ('lt','le','eq')}
    while pack:=list(islice(cursor,BLOCK)):
        p=torch.tensor(pack,dtype=torch.long)
        g,z,_=hidden_atoms(model,p)
        truth_g,truth_v,margin,kind=independent_truth(p)
        got_v,rounded=decode(z,2*radius)
        assert int(truth_v.abs().max())<=2*radius
        ok_g=(g>0)==truth_g
        ok_v=got_v==truth_v
        totals['points']+=len(pack)
        totals['guard_total']+=ok_g.numel()
        totals['guard_exact']+=int(ok_g.sum())
        totals['value_total']+=ok_v.numel()
        totals['value_exact']+=int(ok_v.sum())
        totals['all_atoms_exact_points']+=int((ok_g.all(-1)&ok_v.flatten(1).all(-1)).sum())
        totals['latent_rounded_outside_cap']+=int((rounded.abs()>2*radius).sum())
        for name,sel in (('equality_margin0',(kind==2)&(margin==0)),
                         ('order_margin0',(kind!=2)&(margin==0)),
                         ('margin1',margin.abs()==1)):
            totals[name+'_total']+=int(sel.sum())
            totals[name+'_exact']+=int((sel&ok_g).sum())
        for rel,name in enumerate(by_relation):
            a=ok_g[:,kind==rel]
            by_relation[name][0]+=a.numel()
            by_relation[name][1]+=int(a.sum())
        max_error=max(max_error,float((z-truth_v).abs().max()))
        max_bad=max(max_bad,int((got_v-truth_v).abs().max()))
    if exhaustive:
        assert totals['points']==(2*radius+1)**3-(2*radius-1)**3
    return dict(**totals,radius=radius,cap=2*radius,exhaustive_shell=exhaustive,
                guard_by_relation={k:dict(total=v[0],exact=v[1]) for k,v in by_relation.items()},
                max_abs_latent_value_error=max_error,max_abs_decoded_value_error=max_bad,
                cpu_seconds=process_time()-ct,wall_seconds=perf_counter()-st)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--weights',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--threads',type=int,choices=(1,),default=1)
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    st=perf_counter();ct=process_time()
    model,cfg=load_model(a.weights)
    assert cfg['seed']==a.seed and sum(p.numel() for p in model.parameters())==27
    with torch.inference_mode():
        spot=forward_spot(model)
        exact=[measure(model,shell(r),r,True) for r in RADII]
        stress=[measure(model,targeted(r),r,False) for r in TARGETED]
    out=dict(seed=a.seed,weights_sha256=sha256(a.weights.read_bytes()).hexdigest(),
             parameter_count=27,method='class-grid-free latent centers, nearest integer tie-low with cap 2*radius',
             inference_scope='primitive guard signs and value atoms only; no whole-rule solve, no held panels',
             repeats_value_atoms_by_guard=True,forward_spotcheck=spot,
             results=dict(exhaustive_shells=exact,targeted_nonexhaustive=stress),
             exhaustive_shells=exact,targeted_nonexhaustive=stress,
             cpu_seconds=process_time()-ct,wall_seconds=perf_counter()-st)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open('x') as f:
        f.write(json.dumps(out,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
