"""Read-only attribution of two historical latent atom ambiguity failures.

Replay only these four frozen episode×seed observations. No parameter,
threshold, ranking budget, model source, or sealed panel is changed.
"""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter, process_time

from itertools import permutations
import numpy as np
from audit_hidden_rule_induction_reference import v1_reference
from vm_hidden_rule_program_data import execute, support


CASES={
    'intervention': ('program','hidden-program-ambiguous-04'),
    'replicate': ('contrast','hidden-contrast-ambiguous-02'),
}


# Historical v1 constants; audit does not vary them.
MIN_DEMO_GEOMEAN=.50
MIN_DEMO_PROB=.22
MIN_GUARD_CERTAINTY=.60
MIN_QUERY_PROB=.70
NEAR_BEST_LOG_GAP=1.5
MIN_WIN_FRACTION=.80
ROLES=np.asarray(list(permutations(range(3))))
GUARD=np.asarray([(role,int(subtract),int(zero),rel)
    for role,(i,j,k) in enumerate(ROLES) for subtract in (False,True)
    if subtract or i<j for zero in (True,False) for rel in range(3)])
ARMS=np.asarray(((0,2,0),(0,2,1),(1,2,0),(1,2,1),
                 (1,0,1),(2,3,0),(3,2,1),(0,4,0)))


def probabilities(weights, points):
    """Read-only NumPy port of the published v1 float32 forward equations."""
    def affine(x,name):
        return x @ weights[name+'.weight'].T + weights[name+'.bias']
    def number(n):
        f=n.astype(np.float32)/4
        bits=(np.abs(n)[...,None]>>np.arange(4,-1,-1))&1
        ds=np.concatenate((f[...,None],np.abs(f)[...,None],(n<0)[...,None],
                           (n==0)[...,None],bits),axis=-1).astype(np.float32)
        return affine(np.tanh(affine(ds,'number.0')),'number.2')
    B=len(points)
    ordered=number(points)[:,ROLES]
    role,op,rhs,rel=GUARD.T
    tag=np.concatenate((weights['guard_op.weight'][op],weights['guard_rhs.weight'][rhs],
                        weights['guard_relation.weight'][rel]),axis=-1)
    gi=np.concatenate((ordered[:,role].reshape((B,54,48)),
                       np.broadcast_to(tag,(B,54,16))),axis=-1)
    gl=affine(np.tanh(affine(np.tanh(affine(gi,'guard_model.0')),'guard_model.2')),'guard_model.4').squeeze(-1)
    literal=number(np.asarray([1,-1],dtype=np.int64))
    operands=np.concatenate((ordered,np.broadcast_to(literal,(B,6,2,16))),axis=-2)
    first,second,which=ARMS.T
    at=np.broadcast_to(weights['arm_op.weight'][which],(B,6,8,6))
    vi=np.concatenate((operands[:,:,first],operands[:,:,second],at),axis=-1)
    vl=affine(np.tanh(affine(np.tanh(affine(vi,'value_model.0')),'value_model.2')),'value_model.4')[:,role]
    shifted=vl-vl.max(-1,keepdims=True)
    return 1/(1+np.exp(-gl)),shifted-np.log(np.exp(shifted).sum(-1,keepdims=True))


def saved_prefix_diagnostics(row, old, guard, logp):
    """Replay scores for original saved prefix, never re-rank or change K."""
    n=len(row['demos'])
    t=np.arange(n)
    outputs=np.asarray([y+7 for _,y in row['demos']])
    extracted=logp[t,:,:,outputs]
    p=guard[:-1]>=.5
    plus=(extracted*p[...,None]).sum(0)
    minus=(extracted*(~p[...,None])).sum(0)
    certainty=np.maximum(guard,1-guard)
    results=[]
    for g,l,r in old['factor_ids']:
        prob=extracted[t,g,np.where(p[:,g],l,r)]
        y=logp[-1,g,l if guard[-1,g]>=.5 else r]
        best=int(np.argmax(y))
        s=float(plus[g,l])+float(minus[g,r])
        results.append(dict(guard=g,true_arm=l,false_arm=r,joint_demo_log_likelihood=s,
            demo_geomean_probability=math.exp(s/n),min_demo_probability=float(np.exp(prob.min())),
            min_demo_guard_certainty=float(certainty[:-1,g].min()),
            query_guard_certainty=float(certainty[-1,g]),
            query_value_confidence=float(np.exp(y[best])),query_answer=best-7))
    fit=[p for p in results if p['demo_geomean_probability']>=MIN_DEMO_GEOMEAN
         and p['min_demo_probability']>=MIN_DEMO_PROB
         and p['min_demo_guard_certainty']>=MIN_GUARD_CERTAINTY]
    best=fit[0]['joint_demo_log_likelihood']
    near=[p for p in fit if best-p['joint_demo_log_likelihood']<=NEAR_BEST_LOG_GAP]
    trusted=[p for p in near if p['query_guard_certainty']>=MIN_GUARD_CERTAINTY
             and p['query_value_confidence']>=MIN_QUERY_PROB]
    denom=sum(math.exp(p['joint_demo_log_likelihood']-best) for p in near)
    bins=defaultdict(float)
    for p in trusted:bins[p['query_answer']]+=math.exp(p['joint_demo_log_likelihood']-best)
    lead=min(bins,key=lambda y:(-bins[y],y))
    fraction=bins[lead]/denom
    status='unique' if fraction>=MIN_WIN_FRACTION else 'ambiguous'
    return dict(status=status,answer=lead if status=='unique' else None,candidates=results,
        diagnostics=dict(fit_candidates=len(fit),trusted_query_candidates=len(trusted),vote_fraction=fraction))


def factor(record):
    return record['guard'],record['true_arm'],record['false_arm']


def load_json(path):
    raw=path.read_bytes()
    return json.loads(raw),sha256(raw).hexdigest()


def diagnose(row, exact, by_behavior, saved, actual):
    gold=set(support(row['demos']))
    prefix=[factor(q) for q in actual['candidates']]
    assert prefix==list(map(tuple,saved['factor_ids']))
    assert actual['status']==saved['prediction_status']=='unique'
    assert actual['answer']==saved['prediction']==1
    assert len(gold)==exact.compatible_syntax
    assert set(execute(p,row['query']) for p in gold)==set(exact.possible)
    diag=actual['diagnostics']
    candidates=actual['candidates']
    fit=[p for p in candidates if
         p['demo_geomean_probability']>=MIN_DEMO_GEOMEAN and
         p['min_demo_probability']>=MIN_DEMO_PROB and
         p['min_demo_guard_certainty']>=MIN_GUARD_CERTAINTY]
    best=fit[0]['joint_demo_log_likelihood']
    near=[p for p in fit if best-p['joint_demo_log_likelihood']<=NEAR_BEST_LOG_GAP]
    trust=[p for p in near if p['query_guard_certainty']>=MIN_GUARD_CERTAINTY and
           p['query_value_confidence']>=MIN_QUERY_PROB]
    F,N,T=[{factor(p) for p in ps} for ps in (fit,near,trust)]
    assert len(fit)==diag['fit_candidates'] and len(trust)==diag['trusted_query_candidates']
    votes=defaultdict(float)
    invalid=defaultdict(float)
    denom=sum(math.exp(p['joint_demo_log_likelihood']-best) for p in near)
    for p in trust:
        w=math.exp(p['joint_demo_log_likelihood']-best)
        votes[p['query_answer']]+=w
        if factor(p) not in gold:
            invalid[p['query_answer']]+=w
    assert abs(votes[1]/denom-diag['vote_fraction'])<1e-12
    target=row['query']
    by_out={}
    by_factor={factor(p):p for p in candidates}
    for val in exact.possible:
        relevant=sorted(f for f in gold if execute(f,target)==val)
        summarized=[]
        for xyz in relevant:
            p=by_factor.get(xyz)
            if p is None:
                summarized.append(dict(factors=xyz,stage='not_top32'))
                continue
            stage='not_demo_fit' if xyz not in F else 'outside_near_gap' if xyz not in N else 'query_untrusted' if xyz not in T else 'trusted'
            summarized.append(dict(factors=xyz,rank=prefix.index(xyz)+1,stage=stage,
                predicted=p['query_answer'],demo_log_gap=best-p['joint_demo_log_likelihood'],
                demo_geomean_probability=p['demo_geomean_probability'],
                min_demo_probability=p['min_demo_probability'],
                min_demo_guard_certainty=p['min_demo_guard_certainty'],
                query_value_confidence=p['query_value_confidence'],
                query_guard_certainty=p['query_guard_certainty'],
                vote_weight=math.exp(p['joint_demo_log_likelihood']-best) if xyz in T else 0.0))
        by_out[val]=dict(compatible_syntax=len(relevant),compatible_behaviors=by_behavior[val],
                         stages=dict(Counter(p['stage'] for p in summarized)),
                         compatible_alternative_details=summarized if val!=1 else None,
                         correct_trusted=sum(z.get('stage')=='trusted' and z.get('predicted')==val for z in summarized))
    return dict(id=row['id'],true_possible=exact.possible,true_syntax=exact.compatible_syntax,
       true_behaviors=exact.compatible_behaviors,prefix_complete=len(gold&set(prefix))==len(gold),
       by_exact_output=by_out,near_denominator=denom,trusted_weight=dict(votes),
       incompatible_trusted_weight=dict(invalid),actual_vote_fraction=diag['vote_fraction'],
       fit_count=len(fit),near_count=len(near),trust_count=len(trust))


def main():
    st=perf_counter();ct=process_time()
    state=Path('../vm-math-neural-state')
    ref=v1_reference()
    base={}
    for phase,(source,ident) in CASES.items():
        fp=Path(f'tests/fixtures/vm_hidden_rule_{source}_independent.json')
        src,digest=load_json(fp)
        rows=src['rows'] if isinstance(src,dict) else src
        row=next(r for r in rows if r['id']==ident)
        exact=ref.classification(row['demos'],row['query'])
        assert exact.status=='ambiguous'
        qi=ref.positions[tuple(row['query'])]
        facts=[(ref.positions[tuple(x)],y) for x,y in row['demos']]
        by=Counter(sig[qi] for sig in ref.behaviors if all(sig[j]==y for j,y in facts))
        assert sum(by.values())==exact.compatible_behaviors
        base[phase]=(row,digest,exact,by)
    results={}
    for seed in (37,83):
        wp=state/f'latent-atoms-v1-fit-full-{seed}/weights.npz'
        w_hash=sha256(wp.read_bytes()).hexdigest()
        all_points=[x for row,_,_,_ in base.values() for x in [*(x for x,_ in row['demos']),row['query']]]
        with np.load(wp,allow_pickle=False) as weights:
            gs,vs=probabilities(weights,np.asarray(all_points,dtype=np.int64))
        at=0
        for phase,(row,d,ex,by) in base.items():
            p=state/f'latent-atoms-v1-{phase}-full-model-{seed}/result.json'
            saved,saved_sha=load_json(p)
            assert saved['fixture_sha256']==d and saved['weights_sha256']==w_hash and saved['k']==32
            old=next(r for r in saved['details'] if r['id']==row['id'])
            n=len(row['demos'])+1
            out=saved_prefix_diagnostics(row,old,gs[at:at+n],vs[at:at+n])
            at+=n
            item=diagnose(row,ex,by,old,out)
            item.update(saved_sha256=saved_sha,weights_sha256=w_hash,fixture_sha256=d,seed=seed,phase=phase)
            results[f'{phase}-{seed}']=item
        assert at==len(all_points)
    print(json.dumps(dict(method='read-only float32 NumPy checkpoint forward; score original stored top32 only',results=results,cpu_seconds=process_time()-ct,wall_seconds=perf_counter()-st),
                     indent=2,sort_keys=True))


if __name__=='__main__':
    main()
