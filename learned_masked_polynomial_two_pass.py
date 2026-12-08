"""Optional exact all-witness proof using a cheap packed first observation."""
from collections import Counter
from itertools import product

from experimental_neural_masked_polynomial import parse_skeleton,verify_masked_proposals
from expression_eval import Unsupported


def complete_two_pass(row,backend,routes,*,max_masks=5):
    """Eliminate every first-observation contradiction, batch all later checks.

    A retained branch is a candidate, not a witness. Both proof scopes
    must be exact before any final list or completeness status is returned.
    """
    receipt=Counter()
    proof={}
    out=dict(status="refused",reason=None,answers=[],proof=proof)
    passes=[]
    stage="syntax"
    try:
        if not isinstance(row,dict) or not {"skeleton","choices","observations"}<=row.keys():
            raise Unsupported("two_pass_invalid_row")
        _,m=parse_skeleton(row["skeleton"],max_masks=max_masks)
        obs=row["observations"]
        choices=row["choices"]
        if (not isinstance(choices,(list,tuple)) or not 1<=len(choices)<=3 or
                any(type(op) is not str or op not in ("+","-","*") for op in choices) or
                len(set(choices))!=len(choices) or not isinstance(obs,(list,tuple)) or not 1<=len(obs)<=16):
            raise Unsupported("two_pass_invalid_inputs")
        legal=list(product(choices,repeat=m))

        def checked(vals,observations):
            r=verify_masked_proposals({**row,"observations":observations},backend,routes,vals,max_masks=max_masks)
            sub=r["proof"]
            # Scope is an invariant of the entire equation, not a per-pass
            # work counter. Never add two identical legal cardinalities.
            for k in ("dispatch_calls","alu_calls","comparisons","comparison_products",
                      "comparison_product_dispatches","comparison_lane_dispatches",
                      "comparison_sign_checks","comparisons_shortcut","memo_hits","memo_entries"):
                if type(sub.get(k)) is int:
                    receipt[k]+=sub[k]
            passes.append(dict(status=r["status"],expected_proposals=len(vals),
                               checked=sub.get("assignments_checked",0),observations=len(observations)))
            if r["status"]!="checked":
                raise Unsupported(r["reason"] or "two_pass_unverified")
            if sub["assignments_checked"]!=len(vals) or sub.get("legal_assignment_count")!=len(legal):
                raise Unsupported("two_pass_incomplete_partition")
            legal_values=set(map(tuple,vals))
            found=[tuple(v) for v in r["answers"]]
            if len(found)!=len(set(found)) or not set(found)<=legal_values:
                raise Unsupported("two_pass_lost_branch_provenance")
            return found

        stage="first_observation"
        keep=checked(legal,obs[:1])
        stage="remaining_observations"
        good=checked(keep,obs[1:]) if keep and len(obs)>1 else keep
        if len(keep)>len(legal) or len(good)>len(keep):
            raise Unsupported("two_pass_coverage_mismatch")
        proof.update(legal_assignment_count=len(legal),full_proofs=len(good),
                     eliminated_first=len(legal)-len(keep),eliminated_later=len(keep)-len(good),
                     assignments_covered=len(legal),retained_after_first=len(keep))
        out.update(status="none" if not good else "unique" if len(good)==1 else "ambiguous",answers=[list(q) for q in good])
    except (Unsupported,ValueError) as e:
        out.update(reason=str(e),failure_stage=stage)
    proof.update(receipt)
    proof["passes"]=passes
    return out
