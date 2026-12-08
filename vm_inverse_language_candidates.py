"""Bounded surface spans and candidate equations; no arithmetic or gold roles."""
from itertools import combinations, product
import re


ITEM_FORMS = {
    name: (name, name+"s") for name in
    ("page", "label", "card", "ticket", "box", "panel", "piece", "part", "bottle",
     "packet", "envelope", "can", "tile", "bead", "book", "bag", "widget", "unit", "item")
}
ITEM_FORMS.update(box=("box", "boxes"), copy=("copy", "copies"))
ITEMS = {form: unit for unit, forms in ITEM_FORMS.items() for form in forms}
TIMES = {form: unit for unit in ("second", "minute", "hour", "day")
         for form in (unit, unit+"s")}
ITEM_RX = "(?:"+"|".join(sorted(ITEMS, key=lambda x: (-len(x), x)))+")"
TIME_RX = "(?:"+"|".join(sorted(TIMES, key=lambda x: (-len(x), x)))+")"
PER = r"(?:per|a|an|each)"
MEASURE = re.compile(
    rf"(?<![\w.+/\-])(?P<num>[0-9]+)(?![\w./])\s+"
    rf"(?:(?P<rate>{ITEM_RX})\s+{PER}\s+(?P<period>{TIME_RX})"
    rf"|(?P<time>{TIME_RX})|(?P<amount>{ITEM_RX}))\b", re.ASCII | re.I
)
NUMBER = re.compile(r"[0-9]+", re.ASCII)
QUERY = re.compile(
    rf"\bhow\s+many\s+(?:(?P<item>{ITEM_RX})(?:\s+{PER}\s+(?P<period>{TIME_RX}))?"
    rf"|(?P<time>{TIME_RX}))\b|\b(?P<long>how\s+long)\b"
    rf"|\b(?P<rate>(?:at\s+)?what\s+rate)\b", re.ASCII | re.I
)
MAX_SPANS = 10
MAX_CANDIDATES = 96
FAMILIES = ("rate_time", "equal_output", "parallel_rates")


def enumerate_candidates(text):
    """Return exact character spans and unit-legal role assignments, not answers."""
    return _enumerate(text, ITEMS, MEASURE, QUERY, extended=False)


def _enumerate(text, item_forms, measure, query_pattern, *, extended):
    out = dict(status="refused", reason=None, target=None, spans=[], candidates=[])

    def refuse(reason):
        out["reason"] = reason
        return out

    if (not isinstance(text, str) or not text.isascii() or not 1 <= len(text) <= 1200
            or (not extended and not text.rstrip().endswith("?")) or text.count("?") != 1):
        return refuse("question_bound")
    # Strip only earlier sentence(s) for goal detection, not number extraction.
    q0 = max(text.rfind(".", 0, text.rfind("?")), text.rfind("!", 0, text.rfind("?"))) + 1
    question = text[q0:text.index("?")+1] if extended else text[q0:]
    goal = list(query_pattern.finditer(question))
    if len(goal) != 1:
        return refuse("unsupported_or_multiple_targets")
    g = goal[0].groupdict()
    if g.get("output_item"):
        g["item"],g["period"]=g["output_item"],g["output_period"]
    dim = "rate" if g["period"] or g["rate"] else "time" if g["time"] or g["long"] else "amount"
    item = item_forms[g["item"].lower()] if g["item"] else None
    time = TIMES[(g["period"] or g["time"]).lower()] if g["period"] or g["time"] else None
    out["target"] = dict(dimension=dim, item_unit=item, time_unit=time)
    spans = out["spans"]
    for match in measure.finditer(text):
        p = match.groupdict()
        z = p["num"]
        if len(z) > 2 or (len(z) > 1 and z[0] == "0") or int(z) > 30:
            return refuse("literal_bound")
        x = p["rate"] or p["amount"]
        t = p["period"] or p["time"]
        spans.append(dict(id=len(spans), start=match.start(), end=match.end(),
                          number_start=match.start("num"), number_end=match.end("num"),
                          value=int(z), dimension="rate" if p["rate"] else "time" if p["time"] else "amount",
                          item_unit=item_forms[x.lower()] if x else None, time_unit=TIMES[t.lower()] if t else None))
    if {(m.start(), m.end()) for m in NUMBER.finditer(text)} != {
            (s["number_start"], s["number_end"]) for s in spans}:
        return refuse("unparsed_number")
    if not 2 <= len(spans) <= MAX_SPANS:
        return refuse("quantity_bound")
    by = {key: [s for s in spans if s["dimension"] == key] for key in ("rate", "time", "amount")}
    rate, duration, amount = (by[key] for key in ("rate", "time", "amount"))
    inferred = set()
    candidates = out["candidates"]
    seen = set()

    def add(family, formula, slots):
        iu = {s["item_unit"] for s in slots.values() if s["item_unit"] is not None}
        tu = {s["time_unit"] for s in slots.values() if s["time_unit"] is not None}
        if item is not None:
            iu.add(item)
        if time is not None:
            tu.add(time)
        if len(iu) != 1 or len(tu) != 1:
            return
        units = (next(iter(iu)), next(iter(tu)))
        ix = {role: span["id"] for role, span in slots.items()}
        signature = (family, tuple(ix.items()))
        if signature in seen:
            return
        inferred.add(units)
        seen.add(signature)
        candidates.append(dict(family=family, equation=formula.format(
            **{role: span["value"] for role, span in slots.items()}), slots=ix))

    if dim == "amount":
        for r,t in product(rate,duration):
            add("rate_time", "{rate}*{time}=x", dict(rate=r,time=t))
        for (a,b),t in product(combinations(rate,2),duration):
            add("parallel_rates", "({rate_a}+{rate_b})*{time}=x", dict(rate_a=a,rate_b=b,time=t))
    elif dim == "time":
        for r,a in product(rate,amount):
            add("rate_time", "{rate}*x={amount}", dict(rate=r,amount=a))
        for (a,b),z in product(combinations(rate,2),amount):
            add("parallel_rates", "({rate_a}+{rate_b})*x={amount}", dict(rate_a=a,rate_b=b,amount=z))
    else:
        for t,a in product(duration,amount):
            add("rate_time", "x*{time}={amount}", dict(time=t,amount=a))
        for r,(a,b) in product(rate,combinations(duration,2)):
            add("equal_output", "{rate}*{known_time}=x*{other_time}", dict(rate=r,known_time=a,other_time=b))
            add("equal_output", "{rate}*{known_time}=x*{other_time}", dict(rate=r,known_time=b,other_time=a))
    if not candidates:
        return refuse("no_compatible_roles")
    if len(candidates) > MAX_CANDIDATES or len(inferred) != 1:
        candidates.clear()
        return refuse("candidate_bound" if len(seen) > MAX_CANDIDATES else "ambiguous_units")
    out["target"]["item_unit"], out["target"]["time_unit"] = next(iter(inferred))
    out["status"] = "ok"
    return out


STOP = set("""a an are at and as be by can did do does for from had has have how if in is it long many
of on or per rate that the then they this to was were what when which will with would through during
same equal together combined both""".split()) | set(ITEMS) | set(TIMES)
WORDS = re.compile(r"[a-z]+", re.ASCII)
CLAUSE = re.compile(r"[.!?;,:]|\b(?:while|whereas|but)\b", re.ASCII | re.I)
PARALLEL = re.compile(r"\b(?:together|combined|simultaneously|jointly|at the same time)\b", re.ASCII | re.I)
EQUAL = re.compile(r"\b(?:equal|same|match|matches|identical|as many)\b", re.ASCII | re.I)


def lexical_baseline(text, result=None):
    """Deterministic surface baseline; returns candidate index, or None."""
    out = enumerate_candidates(text) if result is None else result
    if out["status"] != "ok":
        return None
    q0 = max(text.rfind("."), text.rfind("!"))+1
    query = text[q0:]
    wanted = set(WORDS.findall(query.lower())) - STOP
    breaks = [m.start() for m in CLAUSE.finditer(text)]

    def context(ix):
        span = out["spans"][ix]
        start, end = span["start"], span["end"]
        left = max((v+1 for v in breaks if v<start), default=0)
        right = min((v for v in breaks if v>=end), default=len(text))
        return set(WORDS.findall(text[max(left,start-48):min(right,end+24)].lower())) - STOP

    family = ("parallel_rates" if PARALLEL.search(query) else "equal_output" if EQUAL.search(query)
              else "equal_output" if out["target"]["dimension"]=="rate" and EQUAL.search(text[:q0])
              else "rate_time")

    def score(pair):
        i,c = pair
        overlap = {role:len(wanted & context(ix)) for role,ix in c["slots"].items()}
        orient = overlap.get("other_time",0)-overlap.get("known_time",0) if c["family"]=="equal_output" else 0
        return c["family"]==family, orient, sum(overlap.values()), -i

    return max(enumerate(out["candidates"]), key=score)[0]
