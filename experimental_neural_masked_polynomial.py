"""Opt-in exact enumeration of masked polynomial operators with learned bit ALU."""

from itertools import product
import re

import numpy as np

from discrete_fraction_runtime import compare_lanes
from discrete_rational_runtime import product_bits
from experimental_neural_radical_interval import pack_bound, rational_compare
from expression_eval import Unsupported
from train_polynomial_pointer_compiler import Arithmetic, WIDTH


OPS={"+":0,"-":1,"*":2}
_TOKEN=re.compile(r"@[0-9]+|[0-9]+|x|[()+*\-]")
_CONST=re.compile(r"0|[1-9][0-9]?")
_MASK=re.compile(r"@[0-5]")
MAX_NODES=63
MAX_OBSERVATIONS=16
MAX_LANES=4096
_ALL_ASSIGNMENTS=object()


def parse_skeleton(text,*,max_masks=4):
    """Return checked tuple of postorder tape entries and contiguous mask count."""
    if type(max_masks) is not int or max_masks not in (4,5,6):
        raise ValueError("expected four, five or six mask slots")
    if not isinstance(text,str) or not text.isascii() or not 1<=len(text)<=660:
        raise Unsupported("masked_input_bound")
    tokens=_TOKEN.findall(text)
    # Full token coverage, with whitespace allowed only between tokens.
    if "".join(tokens)!="".join(c for c in text if not c.isspace()):
        raise Unsupported("masked_bad_token")
    nodes=[]
    used=set()
    ptr=0

    def take():
        nonlocal ptr
        if ptr>=len(tokens):
            raise Unsupported("masked_incomplete_skeleton")
        t=tokens[ptr]
        ptr+=1
        return t

    def push(node):
        if len(nodes)>=MAX_NODES:
            raise Unsupported("masked_node_bound")
        nodes.append(node)
        return len(nodes)-1

    def tree(depth):
        if depth>18:
            raise Unsupported("masked_depth_bound")
        t=take()
        if t=="x":
            return push(("variable",None,-1,-1,()))
        if _CONST.fullmatch(t) and int(t)<=30:
            return push(("literal",int(t),-1,-1,()))
        if t!="(":
            raise Unsupported("masked_expected_atom")
        l=tree(depth+1)
        op=take()
        if _MASK.fullmatch(op):
            k=int(op[1])
            if k>=max_masks:
                raise Unsupported("masked_slot_bound")
            if k in used:
                raise Unsupported("masked_duplicate_slot")
            used.add(k)
            kind,arg,bind="masked",k,{k}
        elif op in OPS:
            kind,arg,bind="known",OPS[op],set()
        else:
            raise Unsupported("masked_expected_operator")
        r=tree(depth+1)
        if take()!=")":
            raise Unsupported("masked_expected_close")
        deps=tuple(sorted(bind|set(nodes[l][-1])|set(nodes[r][-1])))
        return push((kind,arg,l,r,deps))

    tree(0)
    if ptr!=len(tokens):
        raise Unsupported("masked_trailing_tokens")
    if not used or used!=set(range(len(used))):
        raise Unsupported("masked_noncontiguous_slots")
    return tuple(nodes),len(used)


def _same(a,b):
    # This fast path proves equality of the represented rationals. Different
    # encodings such as 2/4 and 1/2 still go through the learned comparator.
    return a[0]==b[0] and all((x==y).all() for x,y in zip(a[1:],b[1:],strict=True))


def _coalesce_operands(left,right):
    """Merge only byte-identical ordered operands, keeping original fanout."""
    def key(z):
        return int(z[0]),z[1].tobytes(),z[2].tobytes()

    seen={}
    unique_left=[]
    unique_right=[]
    gather=[]
    for a,b in zip(left,right,strict=True):
        pair=(key(a),key(b))
        i=seen.get(pair)
        if i is None:
            i=len(unique_left)
            seen[pair]=i
            unique_left.append(a)
            unique_right.append(b)
        gather.append(i)
    return unique_left,unique_right,gather


def solve_masked(skeleton,choices,observations,backend,routes,*,method="memo",width=24,
                 packed_compare=False,max_masks=4,merge_equal=False):
    """Return the complete sealed operator vectors or an atomic refusal.

    Each candidate is evaluated at every observation before being counted;
    no partial answer list survives overflow. Both methods enumerate the
    same candidate space. Memo caches a node's exact learned values keyed
    only by the operators inside its subtree; other assigned slots cannot
    change that value. Optional lane merging calls the same frozen learned
    operation once for byte-identical ordered operand registers and fans its
    output back to all lanes. Numeric reasoning never decodes host integers.
    """
    return _solve_masked(skeleton,choices,observations,backend,routes,method=method,width=width,
                         packed_compare=packed_compare,max_masks=max_masks,merge_equal=merge_equal)


def _proposal_vectors(vectors,choices,count,legal_count):
    if not isinstance(vectors,(tuple,list)) or len(vectors)>legal_count:
        raise Unsupported("masked_invalid_proposals")
    allowed=set(choices)
    out=[]
    seen=set()
    for vec in vectors:
        if (not isinstance(vec,(tuple,list)) or len(vec)!=count
                or any(type(x) is not str or x not in allowed for x in vec)):
            raise Unsupported("masked_illegal_proposal")
        key=tuple(vec)
        if key in seen:
            raise Unsupported("masked_duplicate_proposal")
        seen.add(key)
        out.append(key)
    return out


def _solve_masked(skeleton,choices,observations,backend,routes,*,method,width,packed_compare,max_masks,
                  proposals=_ALL_ASSIGNMENTS,merge_equal=False):
    subset=proposals is not _ALL_ASSIGNMENTS
    methods={"exhaustive":"exhaustive","reference":"exhaustive",
             "memo":"memo","memoized":"memo","certified":"memo"}
    if (method not in methods or type(width) is not int or width!=WIDTH or type(packed_compare) is not bool
            or type(merge_equal) is not bool or type(max_masks) is not int or max_masks not in (4,5,6)):
        raise ValueError("expected bounded comparison, mask and 24-bit options")
    method=methods[method]
    proof=dict(mask_slots=0,observations=0,assignment_count=0,assignments_checked=0,
               matched_assignments=0,dispatch_calls=0,alu_calls=0,comparison_products=0,
               comparisons=0,comparisons_shortcut=0,memo_hits=0,memo_entries=0,
               comparison_product_dispatches=0,comparison_lane_dispatches=0,
               comparison_sign_checks=0)
    out=dict(status="refused",reason=None,answers=[],method=method,width=width,proof=proof,
             packed_compare=packed_compare,max_masks=max_masks)
    if merge_equal:
        out["merge_equal"]=True
        proof.update(alu_lanes_tried=0,alu_lanes_reused=0,alu_lane_batches_with_merges=0)
    if subset:
        out.update(checked_count=0,matched_count=0)
        proof["legal_assignment_count"]=0
    mode="syntax"
    try:
        nodes,count=parse_skeleton(skeleton,max_masks=max_masks)
        proof["mask_slots"]=count
        if (not isinstance(choices,(list,tuple)) or not 1<=len(choices)<=3
                or any(type(x) is not str or x not in OPS for x in choices)
                or len(set(choices))!=len(choices)):
            raise Unsupported("masked_invalid_choices")
        mode="observations"
        if (not isinstance(observations,(list,tuple))
                or not 1<=len(observations)<=MAX_OBSERVATIONS):
            raise Unsupported("masked_observation_bound")
        inputs=[]
        targets=[]
        for r in observations:
            if not isinstance(r,dict) or set(r)!={"x","y"} or type(r["x"]) is not str or type(r["y"]) is not str:
                raise Unsupported("masked_invalid_observation")
            inputs.append(pack_bound(r["x"],width))
            targets.append(pack_bound(r["y"],width))
        proof["observations"]=len(inputs)
        legal_count=len(choices)**count
        if subset:
            mode="proposals"
            proof["legal_assignment_count"]=legal_count
            chosen=_proposal_vectors(proposals,choices,count,legal_count)
            proof["assignment_count"]=len(chosen)
        else:
            chosen=product(choices,repeat=count)
            proof["assignment_count"]=legal_count
        if proof["assignment_count"]*len(inputs)>MAX_LANES:
            raise Unsupported("masked_lane_bound")
        arithmetic=Arithmetic(backend,routes)
        vectors=[(list(choice),tuple(OPS[x] for x in choice)) for choice in chosen]
        width_obs=len(inputs)
        values={}
        memo=method=="memo"

        def key(i,idx):
            if not memo:
                return idx
            assignment=vectors[idx][1]
            return tuple(assignment[j] for j in nodes[i][-1])

        def get(i,idx):
            v=values[i]
            if nodes[i][0] in ("variable","literal"):
                return v
            return v[key(i,idx)]

        mode="evaluate"
        for i,(kind,arg,l,r,deps) in enumerate(nodes):
            if kind=="variable":
                values[i]=tuple(inputs)
                continue
            if kind=="literal":
                values[i]=(arithmetic.literal(arg),)*width_obs
                continue
            representatives={}
            for idx in range(len(vectors)):
                representatives.setdefault(key(i,idx),idx)
            if memo:
                proof["memo_hits"]+=len(vectors)-len(representatives)
            by_op={}
            for identity,idx in representatives.items():
                assignment=vectors[idx][1]
                op=assignment[arg] if kind=="masked" else arg
                by_op.setdefault(op,[]).append((identity,idx))
            values[i]=stage={}
            for op,jobs in by_op.items():
                # Group both observation lanes and different assignments at
                # this node. Every lane remains tied to its original job and
                # therefore preserves separate witnesses even when values tie.
                x=tuple(z for _,idx in jobs for z in get(l,idx))
                y=tuple(z for _,idx in jobs for z in get(r,idx))
                if len(x)>MAX_LANES:
                    raise Unsupported("masked_lane_bound")
                gather=None
                if merge_equal:
                    proof["alu_lanes_tried"]+=len(x)
                    x,y,gather=_coalesce_operands(x,y)
                    saved=len(gather)-len(x)
                    proof["alu_lanes_reused"]+=saved
                    proof["alu_lane_batches_with_merges"]+=int(saved>0)
                proof["dispatch_calls"]+=1
                try:
                    batch=arithmetic.dispatch(op,x,y)
                finally:
                    proof["alu_calls"]=arithmetic.calls
                if gather is not None:
                    if len(batch)!=len(x):
                        raise Unsupported("masked_invalid_alu_lane_count")
                    batch=tuple(batch[j] for j in gather)
                if len(batch)!=len(jobs)*width_obs:
                    raise Unsupported("masked_invalid_alu_lane_count")
                for j,(identity,_) in enumerate(jobs):
                    stage[identity]=batch[j*width_obs:(j+1)*width_obs]
                if memo:
                    proof["memo_entries"]+=len(jobs)

        matched=[]
        mode="compare"
        if packed_compare:
            # All branch and observation identities are retained even when
            # comparisons share a single packed kernel call.
            pending=[]
            hits=np.ones(len(vectors),dtype=bool)
            for idx,_ in enumerate(vectors):
                for z,y in zip(get(len(nodes)-1,idx),targets,strict=True):
                    proof["comparisons"]+=1
                    if _same(z,y):
                        proof["comparisons_shortcut"]+=1
                    elif z[0]!=y[0]:
                        # Both encodings enforce canonical sign for zero.
                        hits[idx]=False
                        proof["comparison_sign_checks"]+=1
                    else:
                        pending.append((idx,z,y))
            if pending:
                if len(pending)>MAX_LANES:
                    raise Unsupported("masked_lane_bound")
                tab,_,adder,enable=backend
                ln,ld,rn,rd=(np.stack([row[side][register] for row in pending])
                             for side,register in ((1,1),(1,2),(2,1),(2,2)))
                p,o=product_bits(ln,rd,adder,enable)
                q,c=product_bits(rn,ld,adder,enable)
                proof["comparison_product_dispatches"]+=2
                proof["comparison_products"]+=2*len(pending)
                if o.any() or c.any():
                    raise Unsupported("interval_comparison_product_error")
                rel=compare_lanes(p,q,tab)
                proof["comparison_lane_dispatches"]+=1
                if np.any((rel<0)|(rel>2)):
                    raise Unsupported("masked_invalid_comparison")
                for (idx,_,_),r in zip(pending,rel,strict=True):
                    if r!=1:
                        hits[idx]=False
            proof["assignments_checked"]=len(vectors)
            matched=[choice for (choice,_),yes in zip(vectors,hits,strict=True) if yes]
        else:
            for idx,(choice,_) in enumerate(vectors):
                vec=get(len(nodes)-1,idx)
                exact=True
                for z,y in zip(vec,targets,strict=True):
                    proof["comparisons"]+=1
                    if _same(z,y):
                        proof["comparisons_shortcut"]+=1
                    else:
                        sign,p=rational_compare(z,y,backend)
                        proof["comparison_products"]+=p
                        proof["comparison_product_dispatches"]+=p
                        proof["comparison_lane_dispatches"]+=int(p!=0)
                        proof["comparison_sign_checks"]+=int(p==0)
                        if sign:
                            exact=False
                proof["assignments_checked"]+=1
                if exact:
                    matched.append(choice)
        if proof["assignments_checked"]!=proof["assignment_count"]:
            raise Unsupported("masked_incomplete_assignment_coverage")
        if subset:
            out.update(status="checked",answers=matched,checked_count=len(vectors),matched_count=len(matched))
        else:
            out.update(status="none" if not matched else "unique" if len(matched)==1 else "ambiguous",
                       answers=matched)
        proof["matched_assignments"]=len(matched)
    except (Unsupported,ValueError) as err:
        out.update(reason=str(err),failure_stage=mode)
    return out


def solve_row(row,backend,routes,*,method="memo",width=24,packed_compare=False,max_masks=4,merge_equal=False):
    """Consume the published masked-observations row schema without labels."""
    return solve_masked(row["skeleton"],row["choices"],row["observations"],backend,routes,
                        method=method,width=width,packed_compare=packed_compare,max_masks=max_masks,
                        merge_equal=merge_equal)


def verify_masked_proposals(row,backend,routes,vectors,*,max_masks=5,merge_equal=False):
    """Check only a distinct legal subset, with no claim about the complement.

    One pass batches proposal × observation lanes at each expression node.
    Returns checked on exact completion, even with zero tested or matching
    vectors; any reached overflow refuses without reporting partial matches.
    """
    if not isinstance(row,dict) or not {"skeleton","choices","observations"}<=row.keys():
        return dict(status="refused",reason="masked_invalid_row",answers=[],checked_count=0,matched_count=0,
                    failure_stage="syntax",method="memo",width=24,packed_compare=True,max_masks=max_masks,
                    proof=dict(assignment_count=0,assignments_checked=0,matched_assignments=0,
                               legal_assignment_count=0,dispatch_calls=0,alu_calls=0))
    return _solve_masked(row["skeleton"],row["choices"],row["observations"],backend,routes,
                         method="memo",width=WIDTH,packed_compare=True,max_masks=max_masks,proposals=vectors,merge_equal=merge_equal)


solve_masked_polynomial=solve_masked
solve=solve_masked
