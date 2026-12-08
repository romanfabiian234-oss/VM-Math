"""Preserve unseen spelling without changing numeric operand boundaries."""
from learned_gsm_baseline import UNK,tokens

PREFIX="<word-start>"
SUFFIX="<word-end>"
UNKNOWN_CHAR="<char-unknown>"
CHARS=tuple(f"<letter:{x}>" for x in "abcdefghijklmnopqrstuvwxyz")
VOCAB_ADD=(PREFIX,SUFFIX,UNKNOWN_CHAR,*CHARS)
CAP=280


def encode(text,d,mode=None):
    """Both experimental modes preserve exactly the same input length."""
    if mode not in (None,"masked","spelled"):
        raise ValueError("unknown spelling control")
    out=[]
    for word in tokens(text):
        if mode and word not in d and word.isascii() and word.isalpha() and len(word)<=28:
            out.append(d[PREFIX])
            out.extend(d[f"<letter:{c}>"] if mode=="spelled" else d[UNKNOWN_CHAR] for c in word)
            out.append(d[SUFFIX])
        else:
            out.append(d.get(word,UNK))
    return out
