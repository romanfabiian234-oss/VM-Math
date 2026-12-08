"""Sound modular pruning for exact learned masked-polynomial verification."""

from collections.abc import Mapping
from itertools import product
from time import perf_counter

import numpy as np

from experimental_neural_masked_polynomial import (
    MAX_OBSERVATIONS, OPS, WIDTH, parse_skeleton, verify_masked_proposals,
)
from experimental_neural_radical_interval import pack_bound
from expression_eval import Unsupported


PRIMES=(17,31)


def load_field_tables(path,expected_sha256):
    """Load and exhaustively attest the learned cell archive outside inference."""
    from train_verified_masked_field_cells import load_verified_tables
    fields=load_verified_tables(path,expected_sha256)
    # Independent oracle checks all cells once at load. This oracle is
    # deliberately out of solve_field_sieve and outside measured inference.
    for p,field in fields.items():
        x=np.arange(p,dtype=np.int32)
        a,b=x[:,None],x[None,:]
        expected=dict(bit=(2*a+np.arange(2))%p,
                      ops=np.stack(((a+b)%p,(a-b)%p,(a*b)%p)),
                      neg=(-x)%p,inv=np.asarray([p]+[pow(i,-1,p) for i in range(1,p)]))
        if any(not np.array_equal(field[k],value) for k,value in expected.items()):
            raise ValueError(f"exhaustive field cell attestation failed for F{p}")
    return fields


def _validate_tables(fields):
    """Validate the immutable interface of an externally attested field tape."""
    if not isinstance(fields,Mapping) or set(fields)!=set(PRIMES):
        raise Unsupported("invalid_verified_sieve_fields")
    for p in PRIMES:
        field=fields[p]
        shapes={"bit":(p,2),"ops":(3,p,p),"neg":(p,),"inv":(p,)}
        if (not isinstance(field,Mapping) or not shapes.keys()<=field.keys()
                or any(not isinstance(field[k],np.ndarray) or field[k].shape!=shape
                       or field[k].dtype!=np.uint8 or field[k].flags.writeable
                       for k,shape in shapes.items())):
            raise Unsupported("invalid_verified_sieve_cell_tape")
        if int(field["inv"][0])!=p:
            raise Unsupported("invalid_verified_sieve_inverse_guard")


def solve_field_sieve(row,backend,routes,fields,*,max_masks=6,observation_limit=2):
    """Eliminate only proven field mismatches, then exactly check all survivors.

    fields must come from load_field_tables (or the same exhaustive attestor).
    At inference every finite field operator is a frozen indexed cell lookup.
    A rational observation is skipped for a field if either stated denominator
    vanishes there. Surviving residue agreement never suffices as a witness.
    """
    if type(max_masks) is not int or max_masks not in (4,5,6):
        raise ValueError("expected four, five or six slots")
    if type(observation_limit) is not int or observation_limit not in (1,2):
        raise ValueError("at most the first two observations are screened")
    wall=perf_counter()
    proof=dict(mask_slots=0,assignment_count=0,sound_eliminations=0,survivor_count=0,
               exact_count=0,field_gate_lanes=0,bit_scan_lanes=0,field_passes=0,
               skipped_field_passes=0,observation_limit=observation_limit,
               candidate_field_checks=0,alu_calls=0,dispatch_calls=0,passes=[])
    out=dict(status="refused",reason=None,answers=[],proof=proof,max_masks=max_masks)
    phase="attestation"
    try:
        _validate_tables(fields)
        phase="syntax"
        if not isinstance(row,Mapping) or not {"skeleton","choices","observations"}<=row.keys():
            raise Unsupported("masked_invalid_row")
        nodes,count=parse_skeleton(row["skeleton"],max_masks=max_masks)
        proof["mask_slots"]=count
        choices=row["choices"]
        if (not isinstance(choices,(tuple,list)) or not 1<=len(choices)<=3
                or any(type(x) is not str or x not in OPS for x in choices)
                or len(set(choices))!=len(choices)):
            raise Unsupported("masked_invalid_choices")
        phase="observations"
        rows=row["observations"]
        if not isinstance(rows,(tuple,list)) or not 1<=len(rows)<=MAX_OBSERVATIONS:
            raise Unsupported("masked_observation_bound")
        packed=[]
        for z in rows:
            if not isinstance(z,dict) or set(z)!={"x","y"} or any(type(z[k]) is not str for k in ("x","y")):
                raise Unsupported("masked_invalid_observation")
            packed.append((pack_bound(z["x"],WIDTH),pack_bound(z["y"],WIDTH)))
        vectors=list(product(choices,repeat=count))
        ops=np.asarray([[OPS[op] for op in vec] for vec in vectors],dtype=np.uint8)
        alive=np.arange(len(vectors))
        proof["assignment_count"]=len(vectors)

        def bit_scan(bits,cell):
            state=np.zeros(len(bits),dtype=np.uint8)
            for bit in bits.T:
                state=cell[state,bit]
                proof["bit_scan_lanes"]+=len(state)
            return state

        phase="field_sieve"
        for p in PRIMES:
            table=fields[p]
            scan,gate,neg,inv=(table[k] for k in ("bit","ops","neg","inv"))
            # Encoding bounded source literals into bits, not reducing host values.
            literal_ids=[i for i,(kind,*_) in enumerate(nodes) if kind=="literal"]
            literals={}
            if literal_ids:
                bits=np.asarray([[int(b) for b in f"{nodes[i][1]:05b}"] for i in literal_ids],dtype=np.uint8)
                literals=dict(zip(literal_ids,bit_scan(bits,scan),strict=True))
            for j,(x,y) in enumerate(packed[:observation_limit]):
                if not len(alive):
                    break
                start=len(alive)
                n,d=bit_scan(np.stack((x[1],y[1],x[2],y[2])),scan).reshape(2,2)
                if np.any(d==0):
                    proof["skipped_field_passes"]+=1
                    proof["passes"].append(dict(prime=p,observation=j,candidates=start,
                                                eliminated=0,skipped="zero_denominator_residue"))
                    continue
                signs=np.asarray([x[0],y[0]],dtype=bool)
                signed=np.where(signs,neg[n],n)
                xr,yr=gate[2,signed,inv[d]]
                proof["field_gate_lanes"]+=2
                values=[]
                for i,(kind,arg,left,right,_) in enumerate(nodes):
                    if kind=="variable":
                        values.append(xr)
                    elif kind=="literal":
                        values.append(literals[i])
                    else:
                        which=ops[alive,arg] if kind=="masked" else arg
                        z=gate[which,values[left],values[right]]
                        values.append(z)
                        proof["field_gate_lanes"]+=int(z.size)
                keep=values[-1]==yr
                if np.ndim(keep)==0:
                    keep=np.full(start,keep,dtype=bool)
                alive=alive[keep]
                removed=start-len(alive)
                proof["field_passes"]+=1
                proof["candidate_field_checks"]+=start
                proof["sound_eliminations"]+=removed
                proof["passes"].append(dict(prime=p,observation=j,candidates=start,
                                            eliminated=removed,skipped=None))
            if not len(alive):
                break
        proof["survivor_count"]=len(alive)

        phase="exact_verify"
        exact=verify_masked_proposals(row,backend,routes,[vectors[i] for i in alive],max_masks=max_masks)
        proof["exact_proof"]=exact["proof"]
        for k in ("alu_calls","dispatch_calls"):
            proof[k]=exact["proof"][k]
        if exact["status"]!="checked":
            raise Unsupported(exact.get("reason") or "masked_survivors_unresolved")
        proof["exact_count"]=exact["checked_count"]
        if proof["sound_eliminations"]+proof["exact_count"]!=len(vectors) or proof["exact_count"]!=len(alive):
            raise Unsupported("masked_incomplete_sieve_coverage")
        matches=exact["answers"]
        out.update(status="none" if not matches else "unique" if len(matches)==1 else "ambiguous",
                   answers=matches)
    except (Unsupported,ValueError) as exc:
        out.update(reason=str(exc),failure_stage=phase)
    out["elapsed_seconds"]=perf_counter()-wall
    return out


field_sieve=solve_field_sieve
solve=solve_field_sieve
