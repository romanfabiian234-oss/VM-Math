"""Create paired masked-word conditions with equal tokens and protected quantities."""
import re

import numpy as np

from neural_trace_corpus import WORD_VALUES


WORD=re.compile(r"[a-z]{2,}")


def pair(words,seed,step,row,*,mask_token="<masked>",ratio=.18):
    """Mask identical targets; control shuffles only the remaining lexical tokens."""
    if not .05<=ratio<=.30 or mask_token in words:
        raise ValueError("unexpected masking contract")
    eligible=np.asarray([i for i,w in enumerate(words)
                         if WORD.fullmatch(w) and w not in WORD_VALUES],dtype=np.int64)
    if len(eligible)<5:
        raise ValueError("too few lexical tokens for a matched masking window")
    rng=np.random.default_rng(np.random.SeedSequence([889371,seed,step,row]))
    chosen=np.sort(rng.choice(eligible,size=max(1,int(len(eligible)*ratio)),replace=False))
    targets=tuple((int(i),words[i]) for i in chosen)
    context=list(words)
    for i,_ in targets: context[i]=mask_token
    shuffled=context.copy()
    keep=np.setdiff1d(eligible,chosen,assume_unique=True)
    for a,b in zip(keep,rng.permutation(keep),strict=True):
        shuffled[a]=words[b]
    return tuple(context),tuple(shuffled),targets
