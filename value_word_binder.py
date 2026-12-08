"""Learned count/value grounding over longer text with explicit caller-supplied anchors."""
from functools import lru_cache
import re

import numpy as np
import torch
from torch import nn

MAX=112
SPECIAL=("<pad>","<unk>","<x>","<y>","<count>","<money>")
MONEY=r"(?:\$\s*(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]{1,2})?|[0-9]+\s*(?:cents\b|c\b)|[0-9]+(?:\.[0-9]{1,2})?\s+dollars?\b)"


def regular_forms(q):
    """Lexical alias only; no entity/denomination/world knowledge inference."""
    z=re.split(r"([ -])",q)
    head=z[-1]
    aliases={head}
    if head.endswith("ies") and len(head)>3:
        aliases.add(head[:-3]+"y")
    elif head.endswith(("ches","shes","xes","sses","zzes")):
        aliases.add(head[:-2])
    elif head.endswith("s") and not head.endswith(("ss","us","is")):
        aliases.add(head[:-1])
    elif head.endswith("y") and len(head)>2 and head[-2] not in "aeiou":
        aliases.add(head[:-1]+"ies")
    elif head.endswith(("ch","sh","x","ss","zz")):
        aliases.add(head+"es")
    else:
        aliases.add(head+"s")
    base="".join(z[:-1])
    return {base+k for k in aliases}


@lru_cache(maxsize=128)
def scanner(names,aliases=False):
    if len(names)!=2 or names[0]==names[1] or any(not re.fullmatch(r"[a-z]+(?:[- ][a-z]+){0,4}",q) for q in names):
        raise ValueError("invalid explicit names")
    forms=[regular_forms(e) if aliases else {e} for e in names]
    if forms[0] & forms[1]:raise ValueError("ambiguous anchor aliases")
    terms=[(i,max(map(len,v)),"(?:"+"|".join(re.escape(x) for x in sorted(v,key=lambda q:(-len(q),q)))+")")
           for i,v in enumerate(forms)]
    terms.sort(key=lambda q:-q[1])
    x="|".join(rf"(?P<e{i}>(?<![A-Za-z0-9]){pat}(?![A-Za-z0-9]))" for i,_,pat in terms)
    return re.compile(x+"|(?P<money>"+MONEY+r")|(?P<number>[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)|(?P<word>[A-Za-z]+)|(?P<space>\s+)|(?P<punc>[.,?!;:'()/-])",re.ASCII|re.IGNORECASE)


def cents(s):
    a=s.strip().lower().replace(",","")
    if a.startswith("$"):amt=a[1:].strip();unit="dollars"
    elif a.endswith(("dollar","dollars")):amt=a.split()[0];unit="dollars"
    else:amt=re.sub(r"\s*(?:cents|c)$","",a);unit="cents"
    if unit=="cents":return int(amt)
    p=amt.split(".")
    return int(p[0])*100+(int(p[1].ljust(2,"0")) if len(p)==2 else 0)


def encode(text,names,voc,*,aliases=False):
    if not isinstance(text,str) or not text.isascii() or not 0<len(text)<=950:raise ValueError("text bound")
    it=scanner(tuple(names),aliases)
    ids=np.zeros(MAX,dtype=np.int64);units=np.zeros(MAX,dtype=np.int64);val={};ends={};seen=set();n=0;j=0
    for m in it.finditer(text):
        if m.start()!=j:raise ValueError("unsupported glyph")
        j=m.end()
        q=m.lastgroup
        if q=="space":continue
        if n>=MAX:raise ValueError("token bound")
        if q in ("e0","e1"):
            w="<x>" if q=="e0" else "<y>";seen.add(q)
        elif q in ("number","money"):
            t=m.group()
            prior=text[:m.start()].rstrip()
            follow=text[m.end():]
            if prior.endswith("-") or (follow[:1] in (".",",") and follow[1:2].isdigit()) or follow[:1].isdigit():
                raise ValueError("signed, fractional, or ambiguous quantity")
            if len(t)>24:raise ValueError("number bound")
            k=int(t.replace(",","")) if q=="number" else cents(t)
            if k>=2**24:raise ValueError("number bound")
            val[n]=k;ends[n]=(m.start(),m.end());units[n]=1 if q=="number" else 2
            w="<count>" if q=="number" else "<money>"
        else:w=m.group().lower()
        ids[n]=voc.get(w,1);n+=1
    if j!=len(text):raise ValueError("unsupported glyph")
    if len(seen)!=2 or len(val)>24:raise ValueError("anchor or quantity bound")
    return ids,units,val,ends


class ValueBinder(nn.Module):
    def __init__(self,v,d=48):
        super().__init__()
        self.e=nn.Embedding(v,d,padding_idx=0)
        self.p=nn.Embedding(65,d)
        self.seq=nn.GRU(d,d//2,batch_first=True,bidirectional=True)
        self.role=nn.Linear(d,5)
        self.valid=nn.Linear(d,2)

    def forward(self,z):
        v=z.ne(0);pos=torch.arange(z.shape[1],device=z.device)
        i=z.eq(2).long().argmax(1);j=z.eq(3).long().argmax(1)
        d=lambda x:(32+pos[None]-x[:,None]).clamp(0,64)
        h=self.e(z)+self.p(d(i))+.5*self.p(d(j))
        h,_=self.seq(h)
        t=(h*v[:,:,None]).sum(1)/v.sum(1).clamp(min=1)[:,None]
        return self.role(h),self.valid(t)


def pointer_mask(t):
    return torch.stack((t.eq(1),t.eq(2),t.eq(2),t.eq(2)),dim=1)


def recover(probs,valid,units,values,mode):
    if int(valid.argmax())!=1:return None
    if mode=="pointer":
        use=torch.stack((units.eq(1),units.eq(2),units.eq(2),units.eq(2)),dim=0)
        if not use.any(1).all():return None
        pick=probs[:,:4].T.masked_fill(~use,float("-inf")).argmax(1).tolist()
    else:
        label=probs.argmax(1).tolist()
        grouped=[[i for i in values if label[i]==k and int(units[i])==(1 if k==0 else 2)] for k in range(4)]
        if any(len(j)!=1 for j in grouped):return None
        pick=[p[0] for p in grouped]
    if len(set(pick))!=4 or not all(x in values for x in pick):
        return None
    return tuple(values[x] for x in pick),tuple(pick)
