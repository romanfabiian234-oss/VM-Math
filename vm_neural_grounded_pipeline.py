"""Execute public grounded plans with the frozen learned decimal calculator."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
import re

import torch

from audit_neural_plan_execution import arithmetic,calc

_OPS={"+":0,"-":1,"*":2}
_DIGITS=re.compile(r"[0-9]+",re.ASCII)
_BOUND=100_000_000


def load_executor(path,expected_sha256=None):
    """Load the existing DigitNet checkpoint; optionally pin its exact bytes."""
    path=Path(path)
    if expected_sha256 is not None and sha256(path.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError("digit executor checkpoint digest mismatch")
    return arithmetic(path)


def _visible(x):
    if type(x) is int:
        return x if 0<=x<_BOUND else None
    if not isinstance(x,str) or not _DIGITS.fullmatch(x):
        return None
    value=x.lstrip("0") or "0"
    return int(value) if len(value)<=8 else None


@torch.inference_mode()
def execute_learned(net,visible_digits,plan):
    """Dispatch two or three frozen neural operations, with no exact fallback.

    Runtime carries only integers parsed from visible decimal tokens or
    rendered by the pretrained digit head. The old decoder exposes a shared
    failure sentinel; negative, carry overflow, and other neural refusals are
    not inferred by separately solving the arithmetic.
    """
    intermediates=[];trace=[]
    def outcome(status,reason,answer=None):
        return dict(status=status,reason=reason,answer=answer,final=answer,
                    intermediates=intermediates,trace=trace,learned_steps=len(trace),
                    calculator="frozen_neural_unsigned_decimal",exact_fallback=False)
    if plan is None:
        return outcome("refused","no_plan")
    if not isinstance(visible_digits,(list,tuple)):
        return outcome("invalid","expected_physical_decimal_inventory")
    if not isinstance(plan,(list,tuple)) or len(plan) not in (5,7):
        return outcome("invalid","only_two_or_three_operations")
    ids=plan[::2];ops=plan[1::2]
    if any(type(j) is not int or not 0<=j<len(visible_digits) for j in ids):
        return outcome("invalid","pointer_outside_visible_inventory")
    if len(set(ids))!=len(ids):
        return outcome("invalid","reused_visible_pointer")
    if any(not isinstance(a,str) or a not in _OPS for a in ops):
        return outcome("invalid","unsupported_operator")
    selected=[_visible(visible_digits[j]) for j in ids]
    if any(v is None for v in selected):
        return outcome("refused","selected_literal_outside_unsigned_eight_digit_domain")

    running=selected[0]
    for k,(symbol,src,operand) in enumerate(zip(ops,ids[1:],selected[1:])):
        before=running
        # Built-in int exposes denominator=1, precisely the existing callee
        # contract. Its returned rational is just digit-rendering storage.
        rendered=calc(net,_OPS[symbol],running,operand,wide=True)
        receipt=dict(step=k,symbol=symbol,operand_index=src,state_before=before,operand=operand)
        trace.append(receipt)
        if rendered is None or rendered.denominator!=1:
            receipt["status"]="refused"
            return outcome("refused","learned_range_or_carry_refusal")
        running=int(rendered)
        if not 0<=running<_BOUND:
            receipt["status"]="refused"
            return outcome("refused","learned_output_outside_unsigned_eight_digit_domain")
        intermediates.append(running)
        receipt.update(status="ok",state_after=running)
    return outcome("ok","program_complete",running)
