"""Matched scratch WordNet encoder: exact TRAIN token IDs vs V68 hash aliases."""
from __future__ import annotations

from hashlib import sha256
import json

import torch
from torch import nn
from torch.nn import functional as F

from neural_wordnet_relation_v68 import (
    CHAR_VOCAB,EMBED_DIM,Model as V68,WIDTH,WORD_VOCAB,
    collate_words as _collate_words,known_token_set,words,_hash,
)

WORD_ROWS=12_000
WORD_WIDTH=4
ARMS=("indexed","unique","hashed")

def word_id(token,word_index,arm="indexed"):
    """Stable scalar lookup for normalized tokens and collision receipts."""
    if arm not in ARMS:
        raise ValueError("unknown exact/hash arm")
    i=word_index.get(token,0)
    return (_hash(token,WORD_VOCAB) if i else 0) if arm=="hashed" else i


def build_word_index(train_texts):
    """Lexicographically assign unique IDs over only the supplied TRAIN text."""
    if isinstance(train_texts,str):
        raise ValueError("TRAIN input must be an iterable of text strings")
    known=sorted(known_token_set(train_texts))
    if not known or len(known)>=WORD_ROWS:
        raise ValueError("TRAIN vocabulary exceeds fixed exact-index budget")
    return {t:i for i,t in enumerate(known,1)}


def word_index_digest(word_index):
    return sha256(json.dumps(sorted(word_index.items()),ensure_ascii=False,
                             separators=(",",":")).encode()).hexdigest()


def collate_words(texts,word_index,arm="indexed"):
    """Default OOV word ID is always zero; character visibility stays V68."""
    if arm not in ARMS or not isinstance(word_index,dict):
        raise ValueError("expected indexed/hashed arm and frozen TRAIN index")
    texts=list(texts)
    batch=_collate_words(texts,known_words=word_index)
    if arm in ("indexed","unique"):
        ids=torch.zeros_like(batch["word_ids"])
        for j,text in enumerate(texts):
            selected=[word_index.get(w,0) for w in words(text)]
            if any(type(i) is not int or not 0<=i<WORD_ROWS for i in selected):
                raise ValueError("invalid exact word id")
            if selected:ids[j,:len(selected)]=torch.tensor(selected,dtype=torch.long)
        batch["word_ids"]=ids
    return batch


def collate(pairs,word_index,arm="indexed"):
    pairs=list(pairs)
    if not pairs or any(not isinstance(r,(tuple,list)) or len(r)!=2 for r in pairs):
        raise ValueError("expected raw string pairs")
    left,right=zip(*pairs)
    z=collate_words([*left,*right],word_index,arm)
    n=len(pairs)
    return {"left":{k:v[:n] for k,v in z.items()},"right":{k:v[n:] for k,v in z.items()}}


class Model(V68):
    """Exact same tensors and compute per arm; only raw TRAIN IDs differ."""

    def __init__(self,arm="indexed",use_chars=True):
        if arm not in ARMS:
            raise ValueError("arm must be indexed or hashed")
        super().__init__(use_chars=use_chars)
        self.arm=arm
        # Initialize V68 first to retain exact seeds in all char/encoder/head
        # tensors. The word channel is replaced identically in both arms.
        self.word=nn.Embedding(WORD_ROWS,WORD_WIDTH,padding_idx=0)
        self.word_projection=nn.Linear(WORD_WIDTH,WIDTH,bias=False)

    def _encode(self,word_ids,char_ids,token_mask):
        if (word_ids.ndim!=2 or char_ids.ndim!=3 or char_ids.shape[:2]!=word_ids.shape
                or token_mask.shape!=word_ids.shape or token_mask.dtype!=torch.bool):
            raise ValueError("bad lexical encoding shapes")
        b,w,k=char_ids.shape
        e=self.word_projection(self.word(word_ids))*token_mask[...,None]
        char=F.embedding_bag(char_ids.reshape(b*w,k),self.char.weight,
                             mode="mean",padding_idx=0).reshape(b,w,WIDTH)
        char=char*token_mask[...,None]
        known=(word_ids!=0)&token_mask
        cknown=(char_ids!=0).any(-1)&token_mask if self.use_chars else torch.zeros_like(known)
        if not self.use_chars:char=torch.zeros_like(char)
        em=e.sum(1)/known.sum(1,keepdim=True).clamp_min(1)
        cm=char.sum(1)/cknown.sum(1,keepdim=True).clamp_min(1)
        usable=(known|cknown).any(1)
        z=self.compose(torch.cat((em,cm),dim=-1))*usable[:,None]
        return z,usable

    @torch.inference_mode()
    def embed_text(self,texts,word_index,arm=None):
        mode=self.arm if arm is None else arm
        device=self.word.weight.device
        x={k:v.to(device) for k,v in collate_words(texts,word_index,mode).items()}
        return self.encode_with_mask(**x)


IndexedRelationModel=Model
