"""Read Oxford-comma lists of full named statements without guessing scope."""
import re
from pronto_horn import Unsupported
from pronto_sat import ground_clause

NEXT=r'(?=[A-Z][a-z]{1,30} is )'
SPLIT=re.compile(rf',\s*(?:(and|or)\s+)?{NEXT}|\s+(and|or)\s+{NEXT}')


def parse_ground(s):
    delimiters=list(SPLIT.finditer(s))
    if not any(z.group(0).startswith(',') for z in delimiters):
        return ground_clause(s)
    operators={v for z in delimiters for v in z.groups() if v}
    if len(operators)!=1 or not any(delimiters[-1].groups()):
        raise Unsupported('Oxford list lacks an unambiguous final connective')
    start=0
    pieces=[]
    for z in delimiters:
        pieces.append(ground_clause(s[start:z.start()]))
        start=z.end()
    pieces.append(ground_clause(s[start:]))
    k=next(iter(operators))
    for sub in pieces:
        # Do not assimilate an unparenthesized inner opposite-scope
        # connective into a list of complete clauses.
        for predicate in sub[1]:
            if predicate[0]!=k and len(predicate[1])>1:
                raise Unsupported('nested opposite scope')
    return k,tuple(pieces)
