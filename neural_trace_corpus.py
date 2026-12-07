"""Build checked training-only action supervision from optional GSM8K calculations."""
from dataclasses import dataclass
from fractions import Fraction as Q
import ast
from collections import Counter
import json
from operator import add,sub,mul,truediv
from pathlib import Path
import re

from learned_gsm_baseline import NUMBER,read,separate


LITERAL=re.compile(r"(?<![A-Za-z_])-?\d[\d,]*(?:\.\d+)?")
SYMBOLS={ast.Add:("add",add),ast.Sub:("sub",sub),ast.Mult:("mul",mul),ast.Div:("div",truediv)}


@dataclass(frozen=True)
class Action:
    op: str
    left_slots: tuple
    right_slots: tuple
    result: Q


class Unresolved(ValueError):
    pass


def annotation(question,answer):
    """Return a possible gold trace and mention intervals; never used at answer time."""
    work,final=separate(answer)
    if not NUMBER.fullmatch(final):
        raise Unresolved("gold_not_rational")
    target=Q(final)
    refs=list(LITERAL.finditer(question))
    if not 2<=len(refs)<=18:
        raise Unresolved("question_operand_budget")
    values=[Q(x.group().replace(",","")) for x in refs]
    spans=tuple(x.span() for x in refs)
    trace=[]
    fragments=re.findall(r"<<([^<>]{1,140})>>",work)
    if not 1<=len(fragments)<=16:
        raise Unresolved("annotation_budget")
    for item in fragments:
        if item.count("=")!=1:
            raise Unresolved("non_equation_step")
        src,expected=(x.replace(",","").strip() for x in item.split("=",1))
        if not (re.fullmatch(r"[0-9.()+*/ -]+",src) and NUMBER.fullmatch(expected)):
            raise Unresolved("non_arithmetic_annotation")
        staged=[]
        # Intermediate leaves may be identical to an actual question mention:
        # keep all matching pointers rather than picking a meaningless first one.
        def slots(v):
            out=tuple(i for i,n in enumerate(values) if v==n)
            if not out:
                raise Unresolved("new_unexplained_operand")
            return out
        def walk(node,depth=0):
            if depth>8 or len(trace)+len(staged)>=20:
                raise Unresolved("action_budget")
            if isinstance(node,(ast.Constant,ast.UnaryOp)):
                value=ast.get_source_segment(src,node)
                if value is None or not NUMBER.fullmatch(value):
                    raise Unresolved("unexpected_numeric_form")
                v=Q(value)
                return v,slots(v)
            if not isinstance(node,ast.BinOp) or type(node.op) not in SYMBOLS:
                raise Unresolved("unsupported_calculation")
            kind,fn=SYMBOLS[type(node.op)]
            lv,li=walk(node.left,depth+1)
            rv,ri=walk(node.right,depth+1)
            y=fn(lv,rv)
            if max(y.numerator.bit_length(),y.denominator.bit_length())>70:
                raise Unresolved("reference_number_budget")
            staged.append(Action(kind,li,ri,y))
            values.append(y)
            return y,(len(values)-1,)
        try:
            end,in_scope=walk(ast.parse(src,mode="eval").body)
            if not staged or end!=Q(expected):
                raise Unresolved("reference_mismatch")
        except (SyntaxError,ZeroDivisionError,OverflowError):
            raise Unresolved("invalid_reference") from None
        trace.extend(staged)
    if not trace or trace[-1].result!=target:
        raise Unresolved("last_result_differs")
    # Do not accept dead calculations as necessary steps. Backtrack from
    # the final action through all admissible equivalent-value references.
    dependencies={len(trace)-1}
    for j in range(len(trace)-1,-1,-1):
        if j in dependencies:
            dependencies.update(i-len(refs) for i in (*trace[j].left_slots,*trace[j].right_slots) if i>=len(refs))
    if len(dependencies)!=len(trace):
        raise Unresolved("unused_calculation")
    return spans,trace


def audit(data):
    counts=Counter()
    lengths=Counter()
    operations=Counter()
    repeats=0
    examples=read(data,"train")
    for row in examples:
        try:
            s,y=annotation(row["question"],row["answer"])
            counts["structured"]+=1
            lengths[len(y)]+=1
            operations.update(t.op for t in y)
            repeats+=sum(len(t.left_slots)>1 or len(t.right_slots)>1 for t in y)
        except Unresolved as e:
            counts[str(e)]+=1
    return dict(train_rows=len(examples),strict_results=counts,structured_lengths=lengths,
                actions_by_op=operations,actions_with_multiple_pointers=repeats)


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.data),indent=2))
