"""Text-only local role/sign model and deterministic distinct-pointer decode."""
from __future__ import annotations

from itertools import product

import torch
from torch import nn

from neural_transfer_story import VOCAB, WIDTH, collate

NUM_ROLES = 8
PER_HEAD_LIMIT = 12
ROLE_LABELS = ("other", "opening", "event1_minus", "event1_zero", "event1_plus",
               "event2_minus", "event2_zero", "event2_plus")


class Model(nn.Module):
    """One architecture across loss ablations; no numeral identity embeddings."""
    def __init__(self, arm="relational"):
        super().__init__()
        # arm is descriptive only; use identical ops and parameter count.
        self.arm = arm
        self.embedding = nn.Embedding(VOCAB, WIDTH, padding_idx=0)
        self.number_embedding = nn.Parameter(torch.zeros(WIDTH))
        self.compose = nn.Linear(3*WIDTH+2, WIDTH)
        self.encoder = nn.GRU(WIDTH, WIDTH, bidirectional=True, batch_first=True)
        self.roles = nn.Sequential(nn.Linear(3*WIDTH, WIDTH), nn.Tanh(),
                                   nn.Linear(WIDTH, NUM_ROLES))
        self.support = nn.Linear(2*WIDTH, 2)

    def forward(self,tokens,token_mask,num_pos,num_mask,segment,question_mask,question_equal):
        emb = self.embedding(tokens)
        coords = torch.arange(tokens.shape[1],device=tokens.device)
        numeric = ((num_pos[...,None]==coords)&num_mask[...,None]).any(dim=1)
        emb = torch.where(numeric[...,None],self.number_embedding,emb)
        qweight=question_mask.to(emb.dtype)
        question=(emb*qweight[...,None]).sum(1)/qweight.sum(1,keepdim=True).clamp_min(1)
        same=(segment[...,None]==segment[:,None,:])&token_mask[:,None,:]
        sw=same.to(emb.dtype)
        clause=torch.bmm(sw,emb)/sw.sum(-1,keepdim=True).clamp_min(1)
        features=torch.cat((emb,clause,question[:,None,:].expand_as(emb),
                            question_equal[...,None].to(emb.dtype),qweight[...,None]),-1)
        hidden=self.compose(features).tanh()
        pack=nn.utils.rnn.pack_padded_sequence(hidden,token_mask.sum(1).cpu(),
                                               batch_first=True,enforce_sorted=False)
        encoded,_=self.encoder(pack)
        latent,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True,
                                                  total_length=tokens.shape[1])
        summary=(latent*token_mask[...,None]).sum(1)/token_mask.sum(1,keepdim=True).clamp_min(1)
        local=latent.gather(1,num_pos[...,None].expand(-1,-1,2*WIDTH))
        local_clause=clause.gather(1,num_pos[...,None].expand(-1,-1,WIDTH))
        roles=self.roles(torch.cat((local,local_clause),-1))
        roles=roles.masked_fill(~num_mask[...,None],-1e9)
        return dict(role_logits=roles,answerable=self.support(summary))


def choose(logits,num_count=None,*,row=0,require_answerable=False):
    """Joint maximum of local categorical scores with nonselected spans OTHER.

    An event's sign is chosen at its assigned slot, relative to all no/other
    classes. No numeric text, target answers, or arithmetic enters decoding.
    """
    if type(row) is not int or row<0:
        raise ValueError("invalid row")
    r=logits["role_logits"];support=logits["answerable"]
    if r.ndim==3:
        r=r[row]
    if support.ndim==2:
        support=support[row]
    if r.ndim!=2 or r.shape[1]!=NUM_ROLES or support.shape!=(2,):
        raise ValueError("unexpected role/support logits")
    if not torch.isfinite(support).all():
        raise ValueError("nonfinite answerability logits")
    n=len(r)
    if num_count is not None and (type(num_count) is not int or not 0<=num_count<=n):
        raise ValueError("invalid source count")
    r=r[:n if num_count is None else num_count].detach().to(device="cpu",dtype=torch.float64)
    present=torch.isfinite(r).all(-1)&(r[:,0]>-1e8)
    ids=present.nonzero().flatten().tolist()
    sup=support.detach().float().softmax(-1)
    answerable=bool(int(support.argmax()))
    out=dict(plan=None,predicted_answerable=answerable,answerable_probability=float(sup[1]),
             status="refused",reason="too_few_distinct_numeric_slots",physical_numeric_slots=len(ids),
             combinations_considered=0,combinations_scored=0,joint_log_probability=None,
             unconstrained_plan=None,original_collision=False,changed=False)
    if require_answerable and not answerable:
        return {**out,"reason":"model_unsupported"}
    if len(ids)<3:
        return out
    q=r[ids].log_softmax(-1)
    baseline=q[:,0]
    first=q[:,1]
    e1, s1=q[:,2:5].max(-1)
    e2, s2=q[:,5:8].max(-1)
    gains=[{j:float(score[k]-baseline[k]) for k,j in enumerate(ids)} for score in (first,e1,e2)]
    ops=[dict(zip(ids,(sign-1).tolist())) for sign in (s1,s2)]
    top=[sorted(ids,key=lambda j:(-g[j],j))[:PER_HEAD_LIMIT] for g in gains]
    raw=tuple(a[0] for a in top)
    def make(seq):
        a,b,c=seq
        return [a,ops[0][b],b,ops[1][c],c]
    out.update(unconstrained_plan=make(raw),original_collision=len(set(raw))<3,
               candidate_pointer_counts=[len(t) for t in top])
    best,key=None,None
    for seq in product(*top):
        out["combinations_considered"]+=1
        if len(set(seq))!=3:
            continue
        out["combinations_scored"]+=1
        score=sum(a[j] for a,j in zip(gains,seq))
        rank=(-score,seq)
        if key is None or rank<key:
            key=rank;best=seq
    return {**out,"plan":make(best),"changed":raw!=best,"status":"selected",
            "reason":"distinct_assignment",
            "joint_log_probability":float(baseline.sum())-key[0]}


TransferLocalRoleModel=Model
