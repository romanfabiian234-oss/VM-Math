"""TRAIN/dev query-scope contrast: identical ledger story, different query actor.

Private ledgers preserve omitted fields as None (or conflict as two readings).
Labels derive from enumerated legal nonnegative completions, not surface cues.
"""
from itertools import product
from random import Random
import re

_NAMES = {
    "train": (("Ada", "Bo"), ("Nell", "Otto"), ("Cal", "Mae"), ("Jules", "Inez"),
              ("Ruth", "Finn"), ("Paz", "Tess"), ("Wes", "Una"), ("Hugo", "Dot")),
    "dev": (("Edda", "Leif"), ("Rami", "Sela"), ("Luz", "Nico"), ("Bea", "Kian")),
}
_ITEMS = {
    "train": ("buttons", "rings", "pegs", "badges", "washers", "tiles", "magnets", "tabs"),
    "dev": ("clasps", "brooches", "grommets", "clips"),
}
_FIELDS = ("missing_opening", "missing_amount", "missing_direction", "conflicting_copy", "scoped_distractor")


def _options(entry):
    opening, sign1, amount1, sign2, amount2 = entry
    vals = [opening, sign1, amount1, sign2, amount2]
    domains = [range(32), (-1, 1), range(1, 32), (-1, 1), range(1, 32)]
    out = set()
    for a, s, q, t, r in product(*(d if v is None else v if isinstance(v, tuple) else (v,)
                                     for v, d in zip(vals, domains))):
        mid, end = a + s*q, a + s*q + t*r
        if 0 <= a <= 31 and 0 <= mid <= 31 and 0 <= end <= 31:
            out.add(end)
    return out


def _record(who, item, entry, style, dev, scoped):
    """Render facts using placeholders and label positional anchors before text assembly."""
    a, s, q, t, r = entry
    d1 = "added" if s == 1 else "removed"
    d2 = "added" if t == 1 else "removed"
    if isinstance(a, tuple):
        start = (f"one copy reads ~0~ and the other reads ~1~ for the opening count"
                 if dev else f"the two equally authoritative opening copies list ~0~ and ~1~")
        vals = dict(zip((0,1), a))
    elif a is None:
        start = "the opening tally is absent" if dev else "the starting quantity was not recorded"
        vals = {}
    else:
        start = (f"the intake tray contained ~0~ {item}" if dev else f"the opening count was ~0~ {item}")
        vals = {0:a}
    if q is None:
        first = (f"the count was not written down when {item} were {d1}" if dev
                 else f"the first adjustment {d1} an unrecorded number")
    elif s is None:
        first = (f"the intake slip gives ~2~ {item} but not whether they entered or left" if dev
                 else f"the first adjustment lists ~2~ but does not say whether they were added or removed")
        vals[2] = q
    else:
        first = (f"~2~ {item} were {d1}" if dev else f"the first adjustment {d1} ~2~")
        vals[2] = q
    end = (f"~3~ were {d2}" if dev else f"the second adjustment {d2} ~3~")
    vals[3] = r
    extra = ((" A side listing has an unconfirmed figure outside this tray." if dev else
              " A separate shelf entry has a missing count.") if scoped else "")
    if dev:
        text = (f"For {who}, {start}; at inspection {first}, and at dispatch {end}." if style % 2
                else f"{who}'s tray notes say that {start}. During inspection, {first}; during dispatch, {end}.")
    else:
        text = (f"{who}'s ledger: {start}; {first}; {end}." if style % 2
                else f"The record for {who} says {start}. After that, {first}, and then {end}.")
    return text+extra, vals


def _rows(seed, parents, split):
    if type(parents) is not int or not 1 <= parents <= 8192:
        raise ValueError("parents must be 1–8192")
    dev = split=="dev"
    rng = Random(f"vm-neural-transfer-scope/{split}/{seed}")
    rows, seen = [], set()
    for i in range(parents):
        family = _FIELDS[i%len(_FIELDS)]
        while True:
            names = rng.choice(_NAMES[split])
            item = rng.choice(_ITEMS[split])
            style = rng.randrange(2)
            focal = rng.randrange(2)
            givens = [(rng.randint(9,20), rng.choice((-1,1)), rng.randint(1,7),
                       rng.choice((-1,1)), rng.randint(1,6)) for _ in range(2)]
            bad = list(givens[1-focal])
            if family == "missing_opening":
                bad[0] = None
            elif family in ("missing_amount","scoped_distractor"):
                bad[2] = None
            elif family == "missing_direction":
                bad[1] = None
            else:
                bad[0] = tuple(sorted((bad[0], bad[0]+3)))
            givens[1-focal] = tuple(bad)
            possibilities = [_options(r) for r in givens]
            if len(possibilities[focal]) != 1 or len(possibilities[1-focal]) < 2:
                continue
            story, indices, nums = [], [], []
            for actor, record in zip(names,givens):
                line, amounts = _record(actor,item,record,style,dev,family=="scoped_distractor")
                mp = {}
                def insert(match):
                    key = int(match.group(1))
                    mp[key] = len(nums)
                    nums.append(amounts[key])
                    return str(amounts[key])
                story.append(re.sub(r"~([0-3])~",insert,line))
                indices.append(mp)
            story = " ".join(story)
            if story in seen:
                continue
            seen.add(story)
            assert nums == list(map(int,re.findall(r"[0-9]+",story)))
            break
        parent = f"scope-{split}-{seed}-{i:04d}"
        for j, actor in enumerate(names):
            query = (f"What was the number of {item} in {actor}'s tray after dispatch?" if dev else
                     f"How many {item} did {actor} have once both adjustments were done?")
            answer = next(iter(possibilities[j])) if j==focal else None
            mp = indices[j]
            plan = [mp[0],givens[j][1],mp[2],givens[j][3],mp[3]] if j==focal else None
            if plan is not None:
                ia, s, iq, t, ir = plan
                assert nums[ia]+s*nums[iq]+t*nums[ir]==answer
            rows.append({"id":f"{parent}-{j}", "parent":parent, "family":family,
                         "text":story+" "+query, "status":"unique" if j==focal else "unknown",
                         "plan":plan,"answer":answer,"ledger":{
                             "actors":list(names), "item":item,
                             "queried_actor":actor, "entries":givens,
                             "possible_counts":sorted(possibilities[j]),
                         }})
    return rows


def training_rows(seed, parents=256):
    return _rows(seed, parents, "train")


def development_rows(seed, parents=32):
    return _rows(seed, parents, "dev")
