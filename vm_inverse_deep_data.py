"""Sealed raw inverse depth panel, generated with exact labels offline."""
from fractions import Fraction as F
from random import Random
import re

TOK = re.compile(r'\d+|[x=()+*/-]')
CONTROLS = (
    ('x*0 = 0','nonunique_zero_multiplier'),
    ('0*x = 13','inconsistent_zero_multiplier'),
    ('(x+7)/0 = 11','zero_divisor'),
    ('0/(x-3) = 0','nonunique_zero_numerator'),
    ('0/(9-x) = 5','inconsistent_zero_numerator'),
    ('8/(x+3) = 0','inconsistent_nonzero_over_variable'),
    ('x+1 = 4-x','expected_exactly_one_x'),
    ('(25-3) = 11+11','expected_exactly_one_x'),
)


def _s(q):
    if q < 0:
        return f'(0-{_s(-q)})'
    if q.denominator != 1:
        return f'({q.numerator}/{q.denominator})'
    return str(q.numerator)


def _bound(equation):
    ts = TOK.findall(equation)
    if len(ts) > 110 or any(int(t)>30 for t in ts if t.isdigit()):
        return False
    d = peak = 0
    for t in ts:
        d += (t=='(') - (t==')')
        peak = max(peak,d)
    return d == 0 and peak <= 18


def cases():
    rng = Random(318750217)
    out = []
    seen = set()
    for i in range(16):
        fam = ('right_routes','signed_constants','neutral_shells','mixed_routes')[i%4]
        length = 8 + i%5
        for attempt in range(1500):
            sol = F(rng.choice((-1,1))*rng.randrange(1,30), rng.randrange(2,19))
            if sol.denominator == 1 or sol in seen:
                continue
            expr = dec = 'x'
            q = sol
            order = list(range(length))
            rng.shuffle(order)
            forced = {order[0]:('-',1),order[1]:('/',1)}
            for j in range(length):
                op,side = forced.get(j,(rng.choice('+-*/'),rng.randrange(2)))
                options = [F(k) for k in range(-9,10)]
                options.extend(F(k,d) for k in range(-7,8) for d in (2,3) if k%d)
                rng.shuffle(options)
                for k in options:
                    if fam == 'signed_constants' and j in (0,2) and k >= 0:
                        continue
                    if fam == 'neutral_shells' and j == order[2] and op in '+-':
                        k = F(0)
                    if op == '*' and k == 0:
                        continue
                    l,r = (k,q) if side else (q,k)
                    if op == '/' and (r==0 or (side and l==0)):
                        continue
                    nxt = l+r if op=='+' else l-r if op=='-' else l*r if op=='*' else l/r
                    if max(abs(nxt.numerator),nxt.denominator) > 30:
                        continue
                    lit = _s(k)
                    deco = f'({lit}+0)' if j in (2,5) else lit
                    expr = f'({lit}{op}{expr})' if side else f'({expr}{op}{lit})'
                    dec = f'({deco}{op}{dec})' if side else f'({dec}{op}{deco})'
                    q = nxt
                    break
                else:
                    break
            else:
                rhs = f'({_s(q)}+0)' if fam == 'neutral_shells' else _s(q)
                plain = f'{expr} = {rhs}'
                swapped = f'{rhs} = {dec}'
                if not (_bound(plain) and _bound(swapped)):
                    continue
                seen.add(sol)
                parent = f'inverse-deep-v1-{i+1:02}'
                for ident,equation in ((parent,plain),(parent+'-swap',swapped)):
                    out.append(dict(id=ident,family=fam,status='unique',answer=str(sol),
                                    reason=None,equation=equation,parent=parent))
                break
        else:
            raise RuntimeError(i)
    for i,(eq,reason) in enumerate(CONTROLS,1):
        ident = f'inverse-deep-v1-bad-{i:02}'
        out.append(dict(id=ident,family='invalid_control',status='refused',
                        answer=None,reason=reason,equation=eq,parent=ident))
    return out
