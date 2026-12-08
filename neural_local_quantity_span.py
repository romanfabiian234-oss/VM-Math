"""Bounded mention-context indices, independent of position in the story."""
import re

from neural_trace_corpus import WORD_VALUES


ALPHA=re.compile(r"[a-z]+")
BOUNDARIES={"?","!",";",":"}


def neighbors(words,number_positions,*,radius=6):
    """Same local lexical context for a fact after whole-sentence permutations."""
    if not 1<=radius<=12:
        raise ValueError("local frame radius exceeds bounded contract")
    if not all(0<=i<len(words) for i in number_positions):
        raise ValueError("invalid quantity position")
    def boundary(i):
        w=words[i]
        if w in BOUNDARIES: return True
        if w!=".": return False
        return not (0<i<len(words)-1 and words[i-1].isdigit() and words[i+1].isdigit())
    number_positions=set(number_positions)
    result={}
    for loc in sorted(number_positions):
        local=[]
        for direction in (-1,1):
            for offset in range(1,radius+1):
                i=loc+offset*direction
                if i<0 or i>=len(words) or boundary(i):
                    break
                if i not in number_positions and ALPHA.fullmatch(words[i]) and words[i] not in WORD_VALUES:
                    local.append(i)
        result[loc]=tuple(sorted(local))
    return result
