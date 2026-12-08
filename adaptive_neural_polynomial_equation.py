"""Opt-in narrow-first learned polynomial solver with a guarded width retry."""

from time import perf_counter

from experimental_neural_polynomial_equation import solve_equation
from learned_gauss_three import ERR


_RETRY_STAGES=frozenset(("compiler","equation","forward"))
_WORK_KEYS=("compiler_alu","equation_alu","forward_alu","radical_alu","pointer_actions")


def solve_adaptive(equation,syntax,model,backend,routes,*,root_choose=None,address_seed=0):
    """Solve on the legacy 24-bit path; retry only an exact arithmetic overflow.

    The second attempt keeps the caller's address seed and learned policies.
    It uses certified trace replay and existing exact rescalers at 30 bits.
    The standard top-level fields and proof refer to the final attempt;
    attempts and attempt_totals keep metadata/work for the full dispatch.
    """
    attempts=[]
    totals={k:0 for k in _WORK_KEYS}
    totals["elapsed_seconds"]=0.0

    def run(width,wide):
        begin=perf_counter()
        z=solve_equation(equation,syntax,model,backend,routes,width=width,
                         root_choose=root_choose,address_seed=address_seed,trace_only=wide,
                         primitive_cross=wide,monic_cross=wide)
        elapsed=perf_counter()-begin
        p=z.get("proof",{})
        used={k:p.get(k,0) for k in _WORK_KEYS}
        # Do not carry values, traces or roots from any unsuccessful attempt.
        attempts.append(dict(width=width,trace_only=wide,primitive_cross=wide,monic_cross=wide,
                             status=z["status"],reason=z.get("reason"),
                             phase=z.get("failure_stage"),elapsed_seconds=elapsed,**used))
        for k,v in used.items():
            totals[k]+=v
        totals["elapsed_seconds"]+=elapsed
        return z

    z=run(24,False)
    retry=(z["status"]=="refused" and z.get("failure_stage") in _RETRY_STAGES
           and z.get("reason")==ERR[-3])
    if retry:
        z=run(30,True)
    result=dict(z)
    if result["status"]=="refused":
        result.update(value=None,solutions=[],radical_solutions=[],coefficients=None,
                      discriminant=None,forward_verified=False)
    result.update(attempts=attempts,attempt_totals=totals,retried=retry)
    return result
