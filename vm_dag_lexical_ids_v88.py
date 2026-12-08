"""Pinned TRAIN-only exact lexical IDs for the unchanged V79 encoder table."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
import re
import zlib

import torch

from neural_grounded_dag_v79 import collate as _legacy_collate
from neural_transfer_story import tokenize

EXACT_LIMIT=1536
FIRST_FALLBACK=EXACT_LIMIT+1
TABLE_ROWS=2048
FALLBACK_BUCKETS=TABLE_ROWS-FIRST_FALLBACK
_ALPHA=re.compile(r"[a-z]+(?:'[a-z]+)?",re.ASCII)
_DIGEST=re.compile(r"[0-9a-f]{64}",re.ASCII)


def _normal(token):
    return token.lower().replace("’","'")


def build(texts):
    """Descending TRAIN token counts, normalized lexical ties, IDs start at 1."""
    if isinstance(texts,(str,bytes)):
        raise ValueError("TRAIN input must be an iterable of raw strings")
    counts=Counter()
    for text in texts:
        raw,*_=tokenize(text)
        counts.update(w for tok in raw if _ALPHA.fullmatch(w:=_normal(tok)))
    ranked=sorted(counts,key=lambda w:(-counts[w],w))[:EXACT_LIMIT]
    return {w:i for i,w in enumerate(ranked,1)}


def _serialized(lexicon):
    return json.dumps(lexicon,sort_keys=True,ensure_ascii=False,separators=(",",":"),
                      allow_nan=False).encode("utf-8")


def validate_lexicon(lexicon,expected_sha256=None):
    """Validate a saved physical lexicon before exact-arm model evaluation."""
    if not isinstance(lexicon,dict) or len(lexicon)>EXACT_LIMIT:
        raise ValueError("invalid exact lexical inventory")
    ids=[]
    for token,i in lexicon.items():
        if (not isinstance(token,str) or not _ALPHA.fullmatch(token)
                or token!=_normal(token) or type(i) is not int or not 1<=i<=EXACT_LIMIT):
            raise ValueError("invalid exact lexical token or id")
        ids.append(i)
    if sorted(ids)!=list(range(1,len(ids)+1)):
        raise ValueError("exact lexical ids must be contiguous, unique and nonzero")
    if expected_sha256 is not None:
        if (not isinstance(expected_sha256,str) or not _DIGEST.fullmatch(expected_sha256)
                or sha256(_serialized(lexicon)).hexdigest()!=expected_sha256):
            raise ValueError("saved lexical inventory SHA-256 mismatch")
    return lexicon


def lexicon_sha256(lexicon):
    return sha256(_serialized(validate_lexicon(lexicon))).hexdigest()


def validate_metadata(metadata):
    """Exact-arm manifest requires both inline lexicon and authenticated digest."""
    if not isinstance(metadata,dict) or not all(k in metadata for k in ("lexicon","lexicon_sha256")):
        raise ValueError("serialized exact-arm lexicon and digest are required")
    if not isinstance(metadata["lexicon_sha256"],str) or not _DIGEST.fullmatch(metadata["lexicon_sha256"]):
        raise ValueError("serialized lexicon SHA-256 is required")
    return validate_lexicon(metadata["lexicon"],expected_sha256=metadata["lexicon_sha256"])


def token_id(token,lexicon):
    """One ID from a previously validated exact lexicon or disjoint fallback."""
    w=_normal(token)
    ident=lexicon.get(w)
    if ident is not None:return ident
    return FIRST_FALLBACK+zlib.crc32(w.encode("utf-8"))%FALLBACK_BUCKETS


def collate(texts,lexicon=None,*,arm="ordered"):
    """Replace only visible words with a disjoint hash+exact representation.

    Exact mode preserves V79's ordered textual stream. The optional V79
    scramble control can still be accessed through legacy mode; mixing both
    experimental interventions would otherwise break the matched contract.
    """
    texts=list(texts)
    if lexicon is None:
        return _legacy_collate(texts,arm=arm)
    if arm!="ordered":
        raise ValueError("exact lexicon experiment expects ordered raw text")
    validate_lexicon(lexicon)
    base=_legacy_collate(texts,arm="ordered")
    updated=torch.zeros_like(base["words"])
    for row,text in enumerate(texts):
        raw,*_=tokenize(text)
        if len(raw)!=int(base["mask"][row].sum()):
            raise ValueError("new token IDs would change raw physical layout")
        updated[row,:len(raw)]=torch.tensor([token_id(w,lexicon) for w in raw],dtype=torch.long)
    return {**base,"words":updated}
