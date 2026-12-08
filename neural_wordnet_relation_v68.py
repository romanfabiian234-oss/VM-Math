"""Scratch shared word/character encoder for symmetric lexical relations."""
from __future__ import annotations

import re
import zlib

import torch
from torch import nn
from torch.nn import functional as F

WIDTH=16
WORD_VOCAB=2048
CHAR_VOCAB=2048
EMBED_DIM=24
MAX_WORDS=16
MAX_GRAMS=32
_TOKEN=re.compile(r"[a-z]+(?:['’][a-z]+)?",re.ASCII|re.IGNORECASE)


def words(text):
    if not isinstance(text,str):
        raise ValueError("relation input must be a raw text string")
    result=tuple(x.group().lower().replace("’","'") for x in _TOKEN.finditer(text))
    if len(result)>MAX_WORDS:
        raise ValueError("lexical input exceeds bounded token count")
    return result


def known_token_set(texts):
    """Build a frozen known-word mask vocabulary from caller-approved TRAIN."""
    return frozenset(t for s in texts for t in words(s))


def _hash(token,size):
    return 1+zlib.crc32(token.encode())%(size-1)


def _grams(token):
    t="^"+token+"$"
    return tuple(_hash(t[j:j+n],CHAR_VOCAB) for n in (3,4,5)
                 for j in range(len(t)-n+1))[:MAX_GRAMS]


def collate_words(texts,known_words=None):
    """Map raw phrases; unknown word channels can be removed without char loss.

    known_words must be a frozen set of already normalized tokens, e.g. built
    with known_token_set from authorized training text only. None enables all
    hash word IDs and is not a true out-of-vocabulary test.
    """
    xs=[words(t) for t in texts]
    if not xs:
        raise ValueError("empty lexical batch")
    chars=[list(map(_grams,row)) for row in xs]
    w=max(1,max(len(row) for row in xs));k=max(1,max((len(z) for row in chars for z in row),default=0))
    wid=torch.zeros((len(xs),w),dtype=torch.long)
    cid=torch.zeros((len(xs),w,k),dtype=torch.long)
    token_mask=torch.zeros((len(xs),w),dtype=torch.bool)
    for i,row in enumerate(xs):
        for j,token in enumerate(row):
            token_mask[i,j]=True
            if known_words is None or token in known_words:
                wid[i,j]=_hash(token,WORD_VOCAB)
            ch=chars[i][j]
            if ch:cid[i,j,:len(ch)]=torch.tensor(ch,dtype=torch.long)
    return dict(word_ids=wid,char_ids=cid,token_mask=token_mask)


def collate(pairs,known_words=None):
    pairs=list(pairs)
    if not pairs or any(not isinstance(p,(list,tuple)) or len(p)!=2 for p in pairs):
        raise ValueError("expected a batch of raw text pairs")
    left,right=zip(*pairs)
    both=collate_words([*left,*right],known_words=known_words)
    b=len(pairs)
    return {"left":{k:v[:b] for k,v in both.items()},
            "right":{k:v[b:] for k,v in both.items()}}


class Model(nn.Module):
    """One scratch architecture for true, shuffled-label and shuffled-pair fits."""
    def __init__(self,use_chars=True):
        super().__init__()
        if type(use_chars) is not bool:
            raise ValueError("use_chars must be boolean")
        self.use_chars=use_chars
        self.word=nn.Embedding(WORD_VOCAB,WIDTH,padding_idx=0)
        self.char=nn.Embedding(CHAR_VOCAB,WIDTH,padding_idx=0)
        self.compose=nn.Sequential(nn.Linear(2*WIDTH,EMBED_DIM),nn.Tanh(),
                                   nn.Linear(EMBED_DIM,EMBED_DIM))
        self.head=nn.Sequential(nn.Linear(3*EMBED_DIM,2*WIDTH),nn.Tanh(),
                                nn.Linear(2*WIDTH,1))

    def _encode(self,word_ids,char_ids,token_mask):
        if (word_ids.ndim!=2 or char_ids.ndim!=3 or char_ids.shape[:2]!=word_ids.shape
                or token_mask.shape!=word_ids.shape or token_mask.dtype!=torch.bool):
            raise ValueError("bad lexical encoding shapes")
        b,w,k=char_ids.shape
        e=self.word(word_ids)*token_mask[...,None]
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

    def encode(self,word_ids,char_ids,token_mask):
        """Gradient-bearing [B,EMBED_DIM] embedding for candidate/query use."""
        return self._encode(word_ids,char_ids,token_mask)[0]

    def encode_with_mask(self,word_ids,char_ids,token_mask):
        return self._encode(word_ids,char_ids,token_mask)

    def forward(self,left,right):
        a,x=self._encode(**left)
        b,y=self._encode(**right)
        # No concatenation of ordered raw views: score(a,b) exactly score(b,a).
        features=torch.cat((a+b,(a-b).abs(),a*b),dim=-1)
        return self.head(features).squeeze(-1).masked_fill(~(x&y),0.)

    @torch.inference_mode()
    def embed_text(self,texts,known_words=None):
        device=self.word.weight.device
        batch={k:v.to(device) for k,v in collate_words(texts,known_words).items()}
        return self.encode_with_mask(**batch)


RelationModel=Model
