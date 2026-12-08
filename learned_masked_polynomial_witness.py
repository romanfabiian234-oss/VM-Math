"""Short-circuit exact verifier for a proposed order of masked operators."""

from itertools import product
from time import perf_counter

import numpy as np

from discrete_fraction_runtime import compare_lanes
from discrete_rational_runtime import product_bits
from experimental_neural_masked_polynomial import (
    MAX_LANES, MAX_OBSERVATIONS, OPS, _same, parse_skeleton,
)
from experimental_neural_radical_interval import pack_bound
from expression_eval import Unsupported
from train_polynomial_pointer_compiler import Arithmetic, WIDTH


def _space(choices,n,order,append_missing):
    if (not isinstance(choices,(list,tuple)) or not 1<=len(choices)<=3
            or any(type(x) is not str or x not in OPS for x in choices)
            or len(set(choices))!=len(choices)):
        raise Unsupported("witness_invalid_choices")
    legal=list(product(choices,repeat=n))
    allowed=set(legal)
    if not isinstance(order,(list,tuple)) or len(order)>len(legal):
        raise Unsupported("witness_invalid_order")
    seen=set()
    arranged=[]
    for q in order:
        if (not isinstance(q,(list,tuple)) or len(q)!=n
                or any(type(y) is not str for y in q)):
            raise Unsupported("witness_invalid_vector")
        vector=tuple(q)
        if vector not in allowed:
            raise Unsupported("witness_illegal_vector")
        if vector in seen:
            raise Unsupported("witness_duplicate_vector")
        seen.add(vector)
        arranged.append(vector)
    missing=[q for q in legal if q not in seen]
    if missing and not append_missing:
        raise Unsupported("witness_incomplete_order")
    return arranged+missing,len(missing)


def first_witness(row,backend,routes,order,*,batch_size=8,max_masks=5,append_missing=False,first_batch_size=None):
    """Verify one legal matching vector, or prove the absence of every vector.

    Never claims uniqueness: even a fully verified vector ends the search
    without deciding the remaining suffix. Within one prioritized chunk,
    evaluate observations in caller order and remove only certified failures.
    A reached overflow is a refusal, not evidence that a vector is invalid.
    """
    return _search(row,backend,routes,order,batch_size=batch_size,max_masks=max_masks,
                   append_missing=append_missing,first_batch_size=first_batch_size,complete=False)


def complete_after_pruning(row,backend,routes,order,*,batch_size=243,max_masks=5):
    """Return every matching vector after exact short-circuit elimination.

    All legal distinct choices must appear in the supplied order. A branch
    skipped after one certified mismatch is an eliminated branch, not an
    untested one. No answer list is published until all branches are either
    eliminated or satisfy all observations.
    """
    return _search(row,backend,routes,order,batch_size=batch_size,max_masks=max_masks,
                   append_missing=False,first_batch_size=None,complete=True)


def _search(row,backend,routes,order,*,batch_size,max_masks,append_missing,first_batch_size,complete):
    if (type(batch_size) is not int or not 1<=batch_size<=243
            or type(max_masks) is not int or max_masks not in (4,5)
            or type(append_missing) is not bool
            or (first_batch_size is not None and (type(first_batch_size) is not int or not 1<=first_batch_size<=243))):
        raise ValueError("invalid bounded witness options")
    t=perf_counter()
    proof=dict(mask_slots=0,assignment_count=0,appended_assignments=0,
               batches_started=0,branches_started=0,branches_checked=0,
               branches_eliminated=0,fully_verified=0,observations_checked=0,
               alu_calls=0,dispatch_calls=0,comparison_products=0,
               comparison_product_dispatches=0,comparison_lane_dispatches=0,
               comparisons_shortcut=0,comparison_sign_checks=0,memo_hits=0,memo_entries=0)
    if complete:
        out=dict(status="refused",answers=[],reason=None,batch_size=batch_size,
                 max_masks=max_masks,width=WIDTH,proof=proof)
    else:
        out=dict(status="refused",witness=None,reason=None,batch_size=batch_size,
                 max_masks=max_masks,width=WIDTH,first_witness_rank=None,proof=proof,first_batch_size=first_batch_size)
    mode="syntax"
    try:
        if not isinstance(row,dict) or not {"skeleton","choices","observations"}<=row.keys():
            raise Unsupported("witness_invalid_row")
        nodes,n=parse_skeleton(row["skeleton"],max_masks=max_masks)
        proof["mask_slots"]=n
        mode="order"
        vectors,added=_space(row["choices"],n,order,append_missing)
        vectors=tuple(vectors)
        proof["assignment_count"],proof["appended_assignments"]=len(vectors),added
        typed=[tuple(OPS[x] for x in q) for q in vectors]
        mode="observations"
        rows=row["observations"]
        if not isinstance(rows,(tuple,list)) or not 1<=len(rows)<=MAX_OBSERVATIONS:
            raise Unsupported("witness_observation_bound")
        obs=[]
        for r in rows:
            if (not isinstance(r,dict) or set(r)!={"x","y"}
                    or any(type(r[k]) is not str for k in ("x","y"))):
                raise Unsupported("witness_invalid_observation")
            obs.append((pack_bound(r["x"],WIDTH),pack_bound(r["y"],WIDTH)))
        if len(vectors)*len(obs)>MAX_LANES:
            raise Unsupported("witness_lane_bound")
        arithmetic=Arithmetic(backend,routes)
        tab,_,adder,enable=backend
        literals={i:arithmetic.literal(v) for i,(kind,v,_,_,_) in enumerate(nodes) if kind=="literal"}
        memo={}

        def projection(node,idx):
            return tuple(typed[idx][j] for j in nodes[node][-1])

        def evaluate(ids,j):
            values={}
            for i,(kind,arg,l,r,_) in enumerate(nodes):
                if kind=="variable":
                    values[i]=dict.fromkeys(ids,obs[j][0])
                    continue
                if kind=="literal":
                    values[i]=dict.fromkeys(ids,literals[i])
                    continue

                keys={}
                jobs={}
                for idx in ids:
                    key=(i,j,projection(i,idx))
                    keys[idx]=key
                    if key in memo or key in jobs:
                        proof["memo_hits"]+=1
                    else:
                        jobs[key]=idx
                grouped={}
                for key,idx in jobs.items():
                    op=typed[idx][arg] if kind=="masked" else arg
                    grouped.setdefault(op,[]).append((key,idx))
                for op,work in grouped.items():
                    if len(work)>MAX_LANES:
                        raise Unsupported("witness_lane_bound")
                    x=[values[l][idx] for _,idx in work]
                    y=[values[r][idx] for _,idx in work]
                    proof["dispatch_calls"]+=1
                    try:
                        vals=arithmetic.dispatch(op,x,y)
                    finally:
                        proof["alu_calls"]=arithmetic.calls
                    if len(vals)!=len(work):
                        raise Unsupported("witness_invalid_alu_lane_count")
                    for (key,_),val in zip(work,vals,strict=True):
                        memo[key]=val
                    proof["memo_entries"]+=len(vals)
                values[i]={idx:memo[key] for idx,key in keys.items()}
            return values[len(nodes)-1]

        def reconcile(ids,outputs,target):
            pending=[]
            admitted=set()
            for idx in ids:
                z=outputs[idx]
                proof["observations_checked"]+=1
                if _same(z,target):
                    proof["comparisons_shortcut"]+=1
                    admitted.add(idx)
                elif z[0]!=target[0]:
                    # Frozen ALU and literal packer both remove signed zero.
                    proof["comparison_sign_checks"]+=1
                else:
                    pending.append((idx,z))
            if pending:
                ln,ld=(np.stack([z[k] for _,z in pending]) for k in (1,2))
                rn,rd=(np.repeat(v[None],len(pending),axis=0) for v in target[1:])
                p,a=product_bits(ln,rd,adder,enable)
                q,b=product_bits(rn,ld,adder,enable)
                proof["comparison_products"]+=2*len(pending)
                proof["comparison_product_dispatches"]+=2
                if a.any() or b.any():
                    raise Unsupported("witness_compare_overflow")
                compare=compare_lanes(p,q,tab)
                proof["comparison_lane_dispatches"]+=1
                if np.any((compare<0)|(compare>2)):
                    raise Unsupported("witness_invalid_compare")
                admitted.update(idx for (idx,_),rel in zip(pending,compare,strict=True) if rel==1)
            return [idx for idx in ids if idx in admitted]

        accepted=[]
        off=0
        while off<len(vectors):
            span=first_batch_size if off==0 and first_batch_size is not None else batch_size
            end=min(off+span,len(vectors))
            live=list(range(off,end))
            off=end
            proof["batches_started"]+=1
            proof["branches_started"]+=len(live)
            for j,(_,target) in enumerate(obs):
                mode="evaluate"
                values=evaluate(live,j)
                mode="compare"
                survivors=reconcile(live,values,target)
                removed=len(live)-len(survivors)
                proof["branches_eliminated"]+=removed
                proof["branches_checked"]+=removed
                live=survivors
                if not live:
                    break
            if live:
                proof["fully_verified"]+=len(live)
                proof["branches_checked"]+=len(live)
                if complete:
                    accepted.extend(live)
                else:
                    out.update(status="witness",witness=list(vectors[live[0]]),
                               first_witness_rank=live[0]+1)
                    break
        if complete:
            legal=len(vectors)
            if (proof["branches_eliminated"]+proof["fully_verified"]!=legal
                    or proof["branches_checked"]!=legal or proof["branches_started"]!=legal
                    or len(accepted)!=proof["fully_verified"] or len(set(accepted))!=len(accepted)):
                raise Unsupported("witness_incomplete_elimination")
            out.update(status="none" if not accepted else "unique" if len(accepted)==1 else "ambiguous",
                       answers=[list(vectors[i]) for i in accepted])
        elif out["status"]!="witness":
            if proof["branches_eliminated"]!=len(vectors):
                raise Unsupported("witness_incomplete_elimination")
            out["status"]="none"
    except (Unsupported,ValueError) as err:
        out.update(reason=str(err),failure_stage=mode)
    out["elapsed_seconds"]=perf_counter()-t
    return out
