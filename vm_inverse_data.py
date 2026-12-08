"""Fixed inverse-path data; exact arithmetic is used to generate labels offline."""
from fractions import Fraction as F
from functools import lru_cache
from random import Random

BAD = {(3, 7), (7, 3)}  # adjacent variable-on-right subtraction & division


def _width(q):
    return max(abs(q.numerator).bit_length(), q.denominator.bit_length())


def _program(rng, length, forbidden):
    ids = [rng.randrange(8) for _ in range(length)]
    if forbidden:
        j = rng.randrange(length - 1)
        ids[j:j+2] = rng.choice(((3, 7), (7, 3)))
    if any(p in BAD for p in zip(ids, ids[1:])) != forbidden:
        return None
    return ids


@lru_cache(maxsize=1)
def _all(target):
    panels = (
        ('train', 7148123, [('familiar', 384, (1,2,3), False, False)]),
        ('dev', 4389941, [('familiar', 96, (1,2,3), False, False)]),
        ('held', 9557363, [
            ('familiar_len3', 64, (3,), False, False),
            ('unseen_order_len3', 64, (3,), True, False),
            ('unseen_depth', 64, (5,6), False, False),
            ('unseen_order_depth', 64, (5,6), True, False),
            ('signed_rational', 64, (3,), False, True),
            ('valid_zero', 64, (3,), False, False),
        ]),
    )
    out = {}
    seen = set()
    for split, seed, families in panels:
        rng = Random(seed)
        rows = []
        for family, count, lengths, forbidden, rational in families:
            def num():
                p = rng.randrange(23, 1007) if rational else rng.randrange(1, 36)
                d = rng.randrange(13, 98) if rational else rng.choice((1,1,1,2,3,5,7))
                return F(rng.choice((-1,1))*p,d)
            for i in range(count):
                length = lengths[i % len(lengths)]
                for _ in range(10000):
                    ids = _program(rng, length, forbidden)
                    if ids is None:
                        continue
                    known = [num() for _ in ids]
                    sol = num()
                    if family == 'valid_zero':
                        if i % 2 == 0:
                            candidates = [j for j,v in enumerate(ids) if v//2 < 2]
                            if not candidates:
                                continue
                            known[rng.choice(candidates)] = F(0)
                        elif ids[0]//2 != 1:
                            continue
                    if rational and any(q.denominator == 1 or abs(q) < 1 for q in [sol,*known]):
                        continue
                    current = sol
                    for j in reversed(range(length)):
                        op, side = divmod(ids[j],2)
                        if j == 0 and family == 'valid_zero' and i % 2:
                            known[0] = current
                        k = known[j]
                        left,right = (k,current) if side else (current,k)
                        if op == 2 and k == 0:
                            break
                        if op == 3 and (right == 0 or (side and k == 0)):
                            break
                        current = (left+right if op == 0 else left-right if op == 1
                                   else left*right if op == 2 else left/right)
                        if max(_width(k),_width(current)) > 24:
                            break
                    else:
                        steps = tuple((*divmod(v,2), k) for v,k in zip(ids,known))
                        key = current,tuple((op, s if op in (1,3) else 0,k) for op,s,k in steps)
                        if key in seen or _width(sol) > 24:
                            continue
                        seen.add(key)
                        rows.append((f'inverse-v1-{split}-{family}-{i:03}',family,current,steps,sol))
                        break
                else:
                    raise RuntimeError((split,family,i))
        out[split] = tuple(rows)
        if split == target:
            return out


def cases(split):
    """One record: (id, family, rhs, outer-to-inner steps, unique solution)."""
    if split not in ('train','dev','held'):
        raise ValueError(split)
    return list(_all(split)[split])
