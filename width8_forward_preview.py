"""Exact TRAIN-only width triage; not learned execution or held evidence."""
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import argparse
import json
from time import process_time

from column_order_active_screen import plausible
from width_scheduler_data import cases


def fits(x, width):
    return max(abs(x.numerator).bit_length(), x.denominator.bit_length()) <= width


def width_outcome(matrix, width=30, *, forward=True, temporary_width=None):
    """Model storage pressure by checking each explicitly written stage."""
    temporary_width = width if temporary_width is None else temporary_width
    z = [list(r) for r in matrix]
    n = len(z)
    rank = 0
    pivots = []
    for col in range(n):
        possible = [i for i in range(rank, n) if z[i][col]]
        if not possible:
            continue
        pivot = next((i for i in possible if abs(z[i][col]) == 1), possible[0])
        z[rank], z[pivot] = z[pivot], z[rank]
        scale = z[rank][col]
        z[rank] = [x / scale for x in z[rank]]
        if any(not fits(x, width) for x in z[rank]):
            return "forward_divide"
        for i in range(rank + 1 if forward else 0, n):
            k = z[i][col]
            if i == rank or not k:
                continue
            products = [k * x for x in z[rank]]
            if any(not fits(x, temporary_width) for x in products):
                return "forward_multiply"
            row = [a - b for a, b in zip(z[i], products, strict=True)]
            if any(not fits(x, width) for x in row):
                return "forward_subtract"
            z[i] = row
        pivots.append(col)
        rank += 1
    if not forward:
        return "fits"
    vals = [Fraction(0)] * n
    for row, col in reversed(list(enumerate(pivots))):
        rhs = z[row][-1]
        for j in range(n - 1, col, -1):
            prod = vals[j] * z[row][j]
            if not fits(prod, temporary_width):
                return "back_multiply"
            rhs -= prod
            if not fits(rhs, width):
                return "back_subtract"
        vals[col] = rhs
    return "fits"


def evaluate(screen):
    start = process_time()
    data = list(cases("train"))
    for x in json.loads(screen.read_text())["original_for_learning_only"]:
        data.append((x["id"], x["family"], tuple(tuple(Fraction(v) for v in r) for r in x["matrix"])))
    counts = Counter()
    by_family = defaultdict(Counter)
    temporary = defaultdict(Counter)
    for _, family, a in data:
        standard = plausible(a, tuple(range(len(a))), 30)
        if (width_outcome(a, forward=False) == "fits") != standard:
            raise ValueError("staged reference differs")
        step = width_outcome(a)
        for cap in (32, 36, 40, 48, 60):
            for direction in (True, False):
                ok = width_outcome(a, forward=direction, temporary_width=cap) == "fits"
                label = f"{'forward' if direction else 'full'}_scratch_{cap}"
                temporary[label]["fits"] += int(ok)
                temporary[label]["vs_full_additional"] += int(ok and not standard)
                temporary[label]["vs_full_lost"] += int(standard and not ok)
        forward = step == "fits"
        for counter in (counts, by_family[family]):
            counter["parents"] += 1
            counter["full_fit"] += int(standard)
            counter["forward_fit"] += int(forward)
            counter["forward_only"] += int(forward and not standard)
            counter["full_only"] += int(standard and not forward)
            if not forward:
                counter[step] += 1
    return dict(scope="synthetic training-only stage preview, not learned inference or held accuracy",
                counts=counts, by_family=by_family, temporary_storage_width=temporary, cpu_seconds=process_time() - start)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("screen", type=Path)
    print(json.dumps(evaluate(p.parse_args().screen), indent=2, sort_keys=True))
