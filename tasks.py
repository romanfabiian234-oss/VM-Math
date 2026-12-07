"""Synthetic programs. Final task answers come from an affine/rational oracle."""
from collections import namedtuple
from fractions import Fraction
from random import Random

from vmmath import OPS, parse

TRAIN = [
    ["add {n} to the current value", "increase the result by {n}", "boost the total by {n}", "put {n} on top of the value"],
    ["subtract {n} from the current value", "take {n} away from the result", "decrease the total by {n}", "deduct {n} from the value"],
    ["subtract the current value from {n}", "take the result away from {n}", "deduct the total from {n}", "lower {n} by the value"],
    ["multiply the current value by {n}", "scale the result by a factor of {n}", "take {n} times the total", "scale up the value by {n}"],
    ["divide the current value by {n}", "split the result into {n} equal parts and take one", "form the quotient of the total over {n}", "put {n} under the value in a fraction"],
    ["divide {n} by the current value", "split {n} into the result number of equal parts and take one", "form the quotient of {n} over the total", "put {n} over the value in a fraction"],
]
CAL = [
    ["add {n} onto the running total", "increase our value by {n}"],
    ["subtract {n} from the running total", "decrease our value by {n}"],
    ["subtract the running total from {n}", "deduct our value from {n}"],
    ["multiply our value by {n}", "apply a scale factor of {n} to the running total"],
    ["divide our value by {n}", "compute the quotient of the running total over {n}"],
    ["divide {n} by our value", "compute the quotient of {n} over the running total"],
]
HOLDOUT = [
    ["add {n} to whatever is in the register", "raise the running result by {n}", "sum {n} and the result"],
    ["subtract {n} from whatever is in the register", "shave {n} off the running result", "compute the difference with {n} as subtrahend"],
    ["subtract whatever is in the register from {n}", "take the running result off {n}", "compute the difference with {n} as minuend"],
    ["multiply whatever is in the register by {n}", "make the running result {n} times its previous size", "find the product of {n} and the result"],
    ["divide whatever is in the register by {n}", "use {n} as the denominator of the running result", "form a ratio with {n} in the bottom"],
    ["divide {n} by whatever is in the register", "use {n} as the numerator over the running result", "form a ratio with {n} in the top"],
]
Task = namedtuple("Task", "prompt labels answer")
SPLITS = {"calibration":(93,180,2,19), "unseen_operands":(241,240,2,12),
          "new_phrasing":(4821,240,2,35), "compositional":(8271,240,4,35),
          "large_signed":(66589,160,3,999999),
          "order_minimal":(877,160,1,113)}
PAIR = {1: "subtract {n} from the value", 2: "subtract the value from {n}",
        4: "divide the value by {n}", 5: "divide {n} by the value"}


def oracle(start, labels, vals):
    # Independent reference: compose 2x2 Möbius transforms and apply only at the end.
    table = [(1, None, 0, 1), (1,None,0,1), (-1,None,0,1),
             (None,0,0,1), (1,0,0,None), (0,None,1,0)]
    A,B,C,D = 1,0,0,1
    for j,n in zip(labels, vals, strict=True):
        a,b,c,d = (v if v is not None else (-n if j == 1 else n) for v in table[j])
        if c*(A*start+B)+d*(C*start+D) == 0:
            raise ZeroDivisionError
        A,B,C,D = a*A+b*C,a*B+b*D,c*A+d*C,c*B+d*D
    return Fraction(A*start+B,C*start+D)


def panel(split):
    seed,count,steps,bound = SPLITS[split]
    r = Random(seed)
    templates = CAL if split=="calibration" else TRAIN if split=="unseen_operands" else HOLDOUT
    seen = set()
    while len(seen) < count:
        start = r.randint(-bound,bound)
        labels = [r.choice(list(PAIR)) if split=="order_minimal" else r.randrange(len(OPS)) for _ in range(steps)]
        if split == "large_signed":
            start = r.choice((-1,1))*r.randint(10000,bound)
            vals = [r.choice((-1,1))*r.randint(10000,bound) for _ in labels]
        else:
            vals = [r.randint(-bound,bound) or 1 for _ in labels]
        try:
            answer = oracle(start,labels,vals)
        except ZeroDivisionError:
            continue
        ls = [(PAIR[j] if split=="order_minimal" else r.choice(templates[j])).format(n=n) for j,n in zip(labels,vals)]
        prompt = f"Start at {start}; " + "; ".join(ls)
        if prompt in seen: continue
        seen.add(prompt)
        yield Task(prompt,tuple(labels),str(answer))


def training_pool(with_paraphrase=False):
    r = Random(911)
    for i in range(len(OPS)):
        for phrase in TRAIN[i]:
            for prefix in ["", "then ", "after that ", "now ", "next "]:
                for ns in [0,3,-5,13]:
                    # Render numbers before tokenization to exercise the same path as inference.
                    if ns == 0 and i == 4: continue
                    text = f"Start at 2; {prefix}{phrase.format(n=ns)}"
                    yield parse(text)[1][0][0], i
        if with_paraphrase:
            for phrase in EXTRA[i]:
                for prefix in ["", "now ", "then "]:
                    yield parse(f"Start at 2; {prefix}{phrase.format(n=r.choice([-3, 7]))}")[1][0][0], i


# Additional training language for a preregistered second pass; not from the final panel.
EXTRA = [
    ["increment the accumulator by {n}", "combine the accumulator with {n} by summation", "treat {n} as a positive adjustment to the tally"],
    ["reduce the accumulator by {n}", "the tally diminished by {n}", "find the old tally less {n}"],
    ["find {n} less the old tally", "reduce {n} by the accumulator", "the number {n} diminished by the tally"],
    ["calculate the accumulator times {n}", "apply a multiplier of {n} to the tally", "rescale the accumulator by {n}"],
    ["calculate the accumulator per {n} units", "the tally is the dividend and {n} the divisor", "compute accumulator divided by {n}"],
    ["compute {n} divided by the accumulator", "the tally is the divisor and {n} the dividend", "calculate {n} per one tally-sized group"],
]
