"""Count nouns from observed lexical spans rather than a fixed item inventory."""
from functools import lru_cache
import re

from vm_inverse_language_candidates import ITEMS, PER, TIMES, TIME_RX, _enumerate

COUNTFORMS = re.compile(r"\b[0-9]{1,2}\s+([a-z]{3,24})\b", re.I|re.ASCII)
EXCLUDE = set("as was is does goes says has yields runs takes makes stops less plus times per and".split())


def possible_counts(text):
    if not isinstance(text,str) or len(text)>1200:
        return ()
    words={w.casefold() for w in COUNTFORMS.findall(text)}
    return tuple(sorted(w for w in words if w.endswith("s") and not w.endswith("ss")
                        and w not in EXCLUDE and w not in TIMES and w not in ITEMS))


@lru_cache(maxsize=128)
def grammar(new):
    forms=dict(ITEMS)
    for w in new:
        # Exact lexical class, not synonym conversion. Preserve the observed noun.
        forms[w]=w
    ir="(?:"+"|".join(sorted(map(re.escape,forms),key=lambda x:(-len(x),x)))+")"
    m=re.compile(rf"(?<![\w.+/\-])(?P<num>[0-9]+)(?![\w./])\s+"
                 rf"(?:(?P<rate>{ir})\s+{PER}\s+(?P<period>{TIME_RX})"
                 rf"|(?P<time>{TIME_RX})|(?P<amount>{ir}))\b",re.ASCII|re.I)
    q=re.compile(rf"\bhow\s+many\s+(?:(?P<item>{ir})(?:\s+{PER}\s+(?P<period>{TIME_RX}))?"
                 rf"|(?P<time>{TIME_RX}))\b|\b(?P<long>how\s+long)\b"
                 rf"|\b(?P<rate>(?:at\s+)?what\s+rate)\b"
                 rf"|\bwhat\s+[^?]{{0,40}}?\b(?:output|speed|rate)\s+"
                 rf"(?:in\s+)?(?P<output_item>{ir})\s+{PER}\s+(?P<output_period>{TIME_RX})\b",
                 re.ASCII|re.I)
    return forms,m,q


def candidates(text):
    if len(new:=possible_counts(text))>12:
        return dict(status="refused",reason="open_unit_bound",target=None,spans=[],candidates=[])
    return _enumerate(text,*grammar(new),extended=True)
