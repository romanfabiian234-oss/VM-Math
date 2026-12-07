"""A narrow lexical diagnostic, not a general percentage story interpreter."""
import re

NUM = r"(?<![A-Za-z0-9.])\d{1,3}(?:\.\d{1,4})?\s*(?:percent\b|%)"
AFFIRM = (
    r"as the (?:base|reference) they (?:kept|chose) the (?P<base>original|current|opening|latest|initial|updated) (?:amount|balance|level)",
    r"the (?:base|reference) (?:was|is) the (?P<base>original|current|opening|latest|initial|updated) (?:amount|balance|level)",
    r"they used the (?P<base>original|current|opening|latest|initial|updated) (?:amount|balance|level) as the (?:base|reference)",
    r"this rate was applied to the (?P<base>original|current|opening|latest|initial|updated) (?:amount|balance|level)",
)


def base(text):
    """Inspect the second explicit percentage only; unfamiliar wording is unspecified."""
    if not isinstance(text,str) or not 1<=len(text)<=400:
        return "either"
    s=text.lower()
    mentions=list(re.finditer(NUM,s))
    if len(mentions)!=2:
        return "either"
    tail=s[mentions[1].end():].strip(" ,.")
    # No dropping unknown text, quotes, negation, or conflicting assertions.
    for p in AFFIRM:
        m=re.fullmatch(p,tail)
        if m:
            return "initial" if m["base"] in ("original","opening","initial") else "current"
    return "either"
