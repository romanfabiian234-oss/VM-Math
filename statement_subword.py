"""Learned contrast of true vs opaque subword channels for anchored statement binding."""
from hashlib import blake2b

import numpy as np
import torch
from torch import nn

from learned_statement_bind import ConstraintBinder,MAX,TOKEN,tokenize

WAVE=384
GRAM=12


def segments(word,mode):
    if word.startswith("<") or not word.isalpha():return []
    wrapped="^"+word+"$"
    ngrams=[wrapped[i:i+n] for n in (2,3,4) for i in range(len(wrapped)+1-n)]
    ngrams=ngrams[:GRAM]
    source=ngrams if mode=="subword" else [word+"#"+str(i) for i in range(len(ngrams))]
    return [1+int.from_bytes(blake2b(v.encode(),digest_size=4,person=b"vmlex").digest(),"little")%(WAVE-1) for v in source]


def encoding(text,names,vocab,mode,drop=None):
    ids,values,positions=tokenize(text,names,vocab)
    tokens=[t.lower() for t in TOKEN.findall(text) if not t.isspace()]
    grams=np.zeros((MAX,GRAM),dtype=np.int64)
    for i,w in enumerate(tokens):
        if w in names or w.isdigit():continue
        q=segments(w,mode)
        grams[i,:len(q)]=q
        if drop is not None and w.isalpha() and drop.random()<.28:
            ids[i]=1
    return ids,grams,values,positions


class LexicalBinder(ConstraintBinder):
    def __init__(self,vocab_size,d=48):
        super().__init__(vocab_size,d)
        self.gram=nn.Embedding(WAVE,d,padding_idx=0)

    def forward(self,z,code):
        n=z.shape[1];valid=z.ne(0);pos=torch.arange(n,device=z.device)
        x=z.eq(2).to(torch.int64).argmax(1)
        y=z.eq(3).to(torch.int64).argmax(1)
        def dx(c):
            return (pos[None]-c[:,None]+MAX//2).clamp(0,MAX-1)
        chars=self.gram(code)
        denominators=(code.ne(0).sum(2).clamp(min=1).float().sqrt())[:,:,None]
        h=self.e(z)+self.p(dx(x))+.5*self.p(dx(y))+chars.sum(2)/denominators
        h=self.block(h,src_key_padding_mask=~valid)
        summary=(h*valid[:,:,None]).sum(1)/valid.sum(1).clamp(min=1)[:,None]
        return self.kind(summary),self.role(h)
